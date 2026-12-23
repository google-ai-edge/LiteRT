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

import argparse
import array
from collections.abc import Mapping, Sequence
import contextlib
import hashlib
import inspect
import io
import json
import logging
import os
import pathlib
import statistics
import tempfile
import textwrap
import types
from typing import Any
import unittest
from unittest import mock
import weakref

import numpy as np
from PIL import Image
import torch

from litert.vendors.nvidia.benchmark.text2image import bench_torch
from litert.vendors.nvidia.benchmark.text2image import t2i_protocol
from litert.vendors.nvidia.benchmark.text2image import t2i_result
from litert.vendors.nvidia.benchmark.text2image import t2i_testing
from litert.vendors.nvidia.benchmark.text2image import t2i_timing
from litert.vendors.nvidia.benchmark.text2image import t2i_vram

_SIZE = 32  # Image side in the tests: a 2x2 token grid.
_STEPS = 4

# A stand-in for NVIDIA's flux2_pipeline.py, written from the list of
# attributes bench_torch.py uses (design spec, section 7.4). It records how
# it is driven in CALLS.
_STUB_NV_MODULE = textwrap.dedent('''\
    import os
    import types

    import torch

    CALLS = []
    ENGINE_MODULES = 1
    ENGINE_CLASS = None
    WRAP_COMPILED = True
    SAVE_RUNTIME_CACHE = True
    KEEP_ENGINES_ALIVE = False
    SAVE_ON_DETACH = True
    FAIL_DETACH = False


    class _EngineKeeper:
      """Stands for whatever kept an engine alive on the device."""

      def __init__(self):
        self.engines = []


    KEEPER = _EngineKeeper()


    class _RuntimeCache:
      """Saves the runtime cache file when it is detached or released."""

      def __init__(self, path):
        self._path = path

      def save(self):
        if SAVE_RUNTIME_CACHE and self._path and os.path.isdir(
            os.path.dirname(self._path)
        ):
          with open(self._path, 'w') as f:
            f.write('jit kernels')
        self._path = None

      def drop(self):
        self._path = None

      def __del__(self):
        self.save()


    class TorchTensorRTModule(torch.nn.Module):

      def __init__(self, runtime_cache_path=None):
        super().__init__()
        self._runtime_cache = _RuntimeCache(runtime_cache_path)
        if KEEP_ENGINES_ALIVE:
          KEEPER.engines.append(self)

      def forward(self, *args, **kwargs):
        if 'hidden_states' in kwargs:
          return kwargs['hidden_states']
        return args[0]


    class _TensorOutputTransformer(torch.nn.Module):

      def __init__(self, transformer):
        super().__init__()
        self.transformer = transformer

      def forward(
          self,
          hidden_states,
          encoder_hidden_states,
          timestep,
          target_timestep,
          img_ids,
          txt_ids,
      ):
        output = self.transformer(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            timestep=timestep,
            target_timestep=target_timestep,
            img_ids=img_ids,
            txt_ids=txt_ids,
            return_dict=False,
        )
        return output[0] if isinstance(output, (tuple, list)) else output


    class _KeywordEngine(torch.nn.Module):

      def __init__(self, engine, input_names):
        super().__init__()
        self.engine = engine
        self.input_names = list(input_names)
        self.positional_calls = []

      def forward(self, **kwargs):
        args = tuple(kwargs[name] for name in self.input_names)
        self.positional_calls.append(self.input_names)
        return self.engine(*args)


    def configure_weight_streaming(compiled, budget):
      CALLS.append(('configure_weight_streaming', {
          'compiled': type(compiled).__name__,
          'budget': budget,
      }))
      return {'budget': budget, 'applied': True}


    def configure_runtime_cache(compiled, runtime_cache_path):
      CALLS.append(('configure_runtime_cache', {
          'path': runtime_cache_path,
          'compiled': type(compiled).__name__,
      }))
      if FAIL_DETACH:
        raise RuntimeError('cannot change the runtime settings')
      for module in compiled.modules():
        if isinstance(module, TorchTensorRTModule):
          # The old cache handle is saved when it is replaced, or, like an
          # older torch-tensorrt might, dropped as it is.
          if SAVE_ON_DETACH:
            module._runtime_cache.save()
          else:
            module._runtime_cache.drop()
          module._runtime_cache = _RuntimeCache(
              None if runtime_cache_path is None else str(runtime_cache_path)
          )


    class StubTransformer(torch.nn.Module):
      """Like a diffusers model: a module that knows its dtype."""

      @property
      def dtype(self):
        return torch.bfloat16

      def forward(self, x):
        return x


    class _ImageProcessor:

      def pt_to_numpy(self, images):
        return images.cpu().permute(0, 2, 3, 1).float().numpy()


    class StubPipeline:
      """What bench_torch.py needs of a diffusers pipeline."""

      loaded_from = []

      def __init__(self):
        self.transformer = StubTransformer()
        self.image_processor = _ImageProcessor()
        self.dtype = torch.bfloat16
        self.calls = []
        self.progress_bar_config = None
        self.device = None

      @classmethod
      def from_pretrained(cls, path, torch_dtype=None):
        cls.loaded_from.append((path, torch_dtype))
        CALLS.append(('from_pretrained', path))
        return cls()

      def to(self, device):
        self.device = device
        return self

      def set_progress_bar_config(self, **kwargs):
        self.progress_bar_config = kwargs

      def __call__(self, **kwargs):
        self.calls.append(dict(kwargs))
        callback = kwargs.get('callback_on_step_end')
        for step in range(kwargs['num_inference_steps']):
          self.transformer(torch.zeros(1))
          if callback is not None:
            returned = callback(self, step, 1000 - step, {})
            assert returned == {}, returned
        generator = torch.Generator().manual_seed(len(self.calls))
        images = torch.rand(
            (1, 3, kwargs['height'], kwargs['width']), generator=generator
        )
        return types.SimpleNamespace(images=images)


    class CompiledFlux2Transformer(torch.nn.Module):

      def __init__(self, engine_modules, runtime_cache_path):
        super().__init__()
        engine_class = ENGINE_CLASS or TorchTensorRTModule
        self.compiled = torch.nn.Sequential(
            *[engine_class(runtime_cache_path) for _ in range(engine_modules)]
        )

      @property
      def dtype(self):
        return torch.bfloat16

      def forward(self, x):
        return x


    class Flux2FP8TorchTensorRTPipeline:

      def __init__(self, cache_dir='./demo_cache', device='cuda',
                   hf_token=None, enable_engine_cache=False,
                   enable_runtime_cache=False):
        CALLS.append(('init', {
            'cache_dir': cache_dir,
            'device': device,
            'enable_engine_cache': enable_engine_cache,
            'enable_runtime_cache': enable_runtime_cache,
        }))
        self.pipe = None
        self.engine_cache_dir = (
            cache_dir + '/torchtrt_engines' if enable_engine_cache else None
        )
        self.runtime_cache_path = (
            cache_dir + '/runtime.cache' if enable_runtime_cache else None
        )
        os.makedirs(cache_dir, exist_ok=True)
        self.weight_streaming = None

      def _download(self):
        raise AssertionError('the original _download must never run')

      def load(self):
        paths = self._download()
        CALLS.append(('load', tuple(str(path) for path in paths)))
        self.pipe = StubPipeline()
        return 1.5

      def compile_transformer(self, batch_size=1, height=1024, width=1024,
                              weight_streaming_budget=None):
        CALLS.append(('compile_transformer', {
            'batch_size': batch_size,
            'height': height,
            'width': width,
            'weight_streaming_budget': weight_streaming_budget,
            'pipe_is_set': self.pipe is not None,
        }))
        # Like the real capture run: no max_sequence_length is passed.
        self.pipe(
            prompt='',
            num_images_per_prompt=batch_size,
            height=height,
            width=width,
            num_inference_steps=1,
            guidance_scale=1.0,
            output_type='latent',
        )
        if WRAP_COMPILED:
          self.pipe.transformer = CompiledFlux2Transformer(
              ENGINE_MODULES, self.runtime_cache_path
          )
        return {'export': 2.0, 'compile': 30.0, 'jit': 4.0}

      def infer(self, *args, **kwargs):
        raise AssertionError('infer() must never be called')

      def cleanup(self):
        CALLS.append(('cleanup', None))
        self.pipe = None


    def torchtrt_compile_options(engine_cache_dir, *, enable_weight_streaming):
      return {
          'immutable_weights': engine_cache_dir is None,
          'enable_weight_streaming': enable_weight_streaming,
          'engine_cache_dir': engine_cache_dir,
      }
    ''')


def _without_frames(names: list[str]) -> list[str]:
  return [name for name in names if not name.startswith('frame of ')]


class _FakeBackend:
  """A backend that makes deterministic images without any model."""

  def __init__(
      self,
      plan: bench_torch.Plan,
      fail_init: bool = False,
      fail_at: int | None = None,
      constant_image: bool = False,
      cache_file: str | None = None,
      fail_memory_stats: bool = False,
      fail_close: bool = False,
  ):
    self._config = plan.config
    self._fail_memory_stats = fail_memory_stats
    self._fail_close = fail_close
    self._fail_init = fail_init
    self._fail_at = fail_at
    self._constant_image = constant_image
    self._cache_file = cache_file
    self.init_calls = 0
    self.requests: list[t2i_protocol.ImageRequest] = []
    self.prompts: list[str] = []
    self.latents: list[array.array[float]] = []
    self.closed = False

  @classmethod
  def timing(cls, index: int, steps: int = _STEPS) -> t2i_timing.ImageTiming:
    if steps == _STEPS:
      step_ms = (20.0 + index, 21.0, 22.0, 23.0 + 2 * index)
    else:
      step_ms = tuple(20.0 + index + step for step in range(steps))
    return t2i_timing.ImageTiming(
        text_encode_ms=10.0 + index,
        denoise_step_ms=step_ms,
        vae_decode_ms=5.0 + 0.5 * index,
    )

  def init(self) -> dict[str, Any]:
    self.init_calls += 1
    if self._fail_init:
      raise RuntimeError('cannot load the model')
    if self._cache_file:
      os.makedirs(os.path.dirname(self._cache_file), exist_ok=True)
      with open(self._cache_file, 'w') as f:
        f.write('engine bytes')
    return {
        'init': {
            'import_ms': 100.0,
            'load_ms': 200.0,
            'other_ms': 1.0,
            'trt_engine_modules': 0,
        }
    }

  def generate(self, request, prompt, latents):
    if request.index == self._fail_at:
      raise RuntimeError(f'out of memory at image {request.index}')
    self.requests.append(request)
    self.prompts.append(prompt)
    self.latents.append(latents)
    shape = (self._config['height'], self._config['width'], 3)
    if self._constant_image:
      image = np.full(shape, 128, dtype=np.uint8)
    else:
      rng = np.random.default_rng(request.seed)
      image = rng.integers(0, 256, shape, dtype=np.uint8)
    extras = {'postprocess_ms': 0.25, 'finite': True}
    return self.timing(request.index, self._config['steps']), image, extras

  def memory_stats(self) -> dict[str, float | None]:
    if self._fail_memory_stats:
      raise RuntimeError('CUDA error: insufficient driver')
    return {
        'torch_max_memory_allocated_mib': 15190.5,
        'torch_max_memory_reserved_mib': 15400.0,
    }

  def close(self) -> None:
    self.closed = True
    if self._fail_close:
      raise RuntimeError('CUDA error while releasing')


class BenchTorchTestCase(unittest.TestCase):

  def setUp(self):
    super().setUp()
    temporary = tempfile.TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    self.tmp = temporary.name
    self.latents_dir = os.path.join(self.tmp, 'latents dir')
    self.latents_path = t2i_testing.write_latents(
        self.latents_dir, _SIZE, _SIZE, 16
    )
    self.model_dir = os.path.join(self.tmp, 'model')
    self._touch(os.path.join(self.model_dir, 'model_index.json'))
    self.flux3_model_dir = os.path.join(self.tmp, 'flux3 model')
    self._touch(os.path.join(self.flux3_model_dir, 'modular_model_index.json'))
    self._touch(
        os.path.join(self.flux3_model_dir, 'transformer', 'config.json')
    )
    self.flux3_fp8_checkpoint = os.path.join(
        self.flux3_model_dir, 'variants', 'fp8r', 'model.safetensors'
    )
    self._touch(self.flux3_fp8_checkpoint)
    self.fp8_checkpoint = os.path.join(self.tmp, 'fp8', 'fp8.safetensors')
    self._touch(self.fp8_checkpoint)
    self.nv_demo_dir = os.path.join(self.tmp, 'nv demo')
    self._touch(
        os.path.join(self.nv_demo_dir, 'flux2_pipeline.py'), _STUB_NV_MODULE
    )
    self.out_dir = os.path.join(self.tmp, 'runs', 'run a')
    self.cache_dir = os.path.join(self.tmp, 'cache', 'config a')
    self.backends: list[_FakeBackend] = []
    # bench_torch pins environment variables, the temporary directory and the
    # root logger of the process; give every test a clean copy of each.
    self.enterContext(mock.patch.dict(os.environ))
    self.enterContext(mock.patch.object(tempfile, 'tempdir', tempfile.tempdir))
    root = logging.getLogger()
    handlers = list(root.handlers)
    level = root.level
    self.addCleanup(self._restore_logging, handlers, level)

  def _restore_logging(self, handlers, level):
    root = logging.getLogger()
    for handler in list(root.handlers):
      if handler not in handlers:
        root.removeHandler(handler)
        handler.close()
    root.setLevel(level)

  def _touch(self, path: str, content: str = '') -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
      f.write(content)

  def smi_flags(self) -> list[str]:
    flags = []
    for element in t2i_testing.program_argv('fake_nvidia_smi'):
      flags += ['--nvidia_smi_cmd', element]
    return flags + ['--vram_interval_ms', '20']

  def eager_argv(self, *extra: str) -> list[str]:
    return [
        '--mode', 'eager',
        '--model_dir', self.model_dir,
        '--latents_dir', self.latents_dir,
        '--out_dir', self.out_dir,
        '--height', str(_SIZE),
        '--width', str(_SIZE),
        '--max_sequence_length', '256',
        '--env_name', 'test',
        *self.smi_flags(),
        *extra,
    ]  # pyformat: disable

  def trt_argv(self, mode: str, *extra: str) -> list[str]:
    argv = self.eager_argv(
        '--nv_demo_dir', self.nv_demo_dir,
        '--cache_dir', self.cache_dir,
        '--allow_unpinned_nv_demo',
        *extra,
    )  # pyformat: disable
    argv[1] = mode
    if mode == 'trt_demo':
      argv += ['--fp8_checkpoint', self.fp8_checkpoint]
    if '--cache_state' not in extra:
      argv += ['--cache_state', 'cold']
    return argv

  def flux3_argv(self, mode: str = 'eager', *extra: str) -> list[str]:
    argv = [
        '--model', 'flux3-image-klein',
        '--mode', mode,
        '--model_dir', self.flux3_model_dir,
        '--latents_dir', self.latents_dir,
        '--out_dir', self.out_dir,
        '--height', str(_SIZE),
        '--width', str(_SIZE),
        '--max_sequence_length', '80',
        '--env_name', 'f3',
        *self.smi_flags(),
        *extra,
    ]  # pyformat: disable
    if mode == 'trt_fp16':
      argv += [
          '--nv_demo_dir', self.nv_demo_dir,
          '--cache_dir', self.cache_dir,
          '--allow_unpinned_nv_demo',
      ]  # pyformat: disable
      if '--cache_state' not in extra:
        argv += ['--cache_state', 'cold']
    return argv

  def fake_factory(self, **options):
    def factory(args: argparse.Namespace, plan: bench_torch.Plan):
      del args
      backend = _FakeBackend(plan, **options)
      self.backends.append(backend)
      return backend

    return factory

  def run_main(self, argv, backend_factory=None) -> tuple[int, str, str]:
    """Runs bench_torch.main; returns (exit status, stdout, stderr)."""
    stdout = io.StringIO()
    stderr = io.StringIO()
    factory = backend_factory or self.fake_factory()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
      status = bench_torch.main(argv, backend_factory=factory)
    return status, stdout.getvalue(), stderr.getvalue()

  def result(self, out_dir: str | None = None) -> dict[str, Any]:
    path = os.path.join(out_dir or self.out_dir, 'result.json')
    with open(path, encoding='utf-8') as f:
      return json.load(f)


class UsageTest(BenchTorchTestCase):

  def test_help_exits_0(self):
    status, stdout, _ = self.run_main(['--help'])
    self.assertEqual(0, status)
    self.assertIn('--max_sequence_length', stdout)
    self.assertIn('--no_capture_console', stdout)

  def test_trt_demo_with_model_dir_needs_fp8_checkpoint(self):
    argv = self.trt_argv('trt_demo')
    position = argv.index('--fp8_checkpoint')
    del argv[position : position + 2]
    status, _, stderr = self.run_main(argv)
    self.assertEqual(2, status)
    self.assertIn('--fp8_checkpoint', stderr)

  def test_trt_modes_need_their_directories_and_cache_state(self):
    for mode in ('trt_demo', 'trt_fp16'):
      for flag in ('--nv_demo_dir', '--cache_dir', '--cache_state'):
        with self.subTest(mode=mode, flag=flag):
          argv = self.trt_argv(mode)
          position = argv.index(flag)
          del argv[position : position + 2]
          status, _, stderr = self.run_main(argv)
          self.assertEqual(2, status)
          self.assertIn(flag, stderr)

  def test_other_usage_errors(self):
    for extra, message in (
        (['--height', '250'], 'multiple of 16'),
        (['--env_name', 'Has Space'], 'env_name'),
        (['--weight_streaming_budget', '1.5'], 'weight_streaming_budget'),
        (['--num_timed', '0'], 'num_timed'),
        (['--max_sequence_length', '300'], 'max_sequence_length'),
    ):
      with self.subTest(extra=extra):
        status, _, stderr = self.run_main(self.eager_argv(*extra))
        self.assertEqual(2, status)
        self.assertIn(message, stderr)
    self.assertFalse(os.path.exists(self.out_dir))

  def test_no_model_location_is_a_usage_error(self):
    argv = self.eager_argv()
    position = argv.index('--model_dir')
    del argv[position : position + 2]
    status, _, stderr = self.run_main(argv)
    self.assertEqual(2, status)
    self.assertIn('--hf_home', stderr)

  def test_model_mode_and_text_length_mismatches_are_usage_errors(self):
    # X5
    cases = (
        (
            self.flux3_argv('eager'),
            '--max_sequence_length',
            '256',
            'flux3-image-klein',
        ),
        (
            self.eager_argv(),
            '--max_sequence_length',
            '80',
            'flux2-klein-4b',
        ),
    )
    for argv, flag, value, model_name in cases:
      with self.subTest(model=model_name, flag=flag, value=value):
        argv[argv.index(flag) + 1] = value
        status, _, stderr = self.run_main(argv)
        self.assertEqual(2, status)
        self.assertIn(model_name, stderr)

    for argv, model_name, expected in (
        (
            self.flux3_argv(
                'trt_demo',
                '--nv_demo_dir',
                self.nv_demo_dir,
                '--cache_dir',
                self.cache_dir,
                '--cache_state',
                'cold',
            ),
            'flux3-image-klein',
            "NVIDIA's demo has no FLUX.3 path",
        ),
        (
            self.eager_argv(),
            'flux2-klein-4b',
            'no maintained eager FP8 path',
        ),
    ):
      if model_name == 'flux2-klein-4b':
        argv[argv.index('--mode') + 1] = 'eager_fp8'
      with self.subTest(model=model_name, expected=expected):
        status, _, stderr = self.run_main(argv)
        self.assertEqual(2, status)
        self.assertIn(model_name, stderr)
        self.assertIn(expected, stderr)


class DryRunTest(BenchTorchTestCase):

  def test_dry_run_prints_the_plan_and_creates_nothing(self):
    before = sorted(os.listdir(self.tmp))
    status, stdout, _ = self.run_main(self.eager_argv('--dry_run'))
    self.assertEqual(0, status)
    plan = json.loads(stdout)
    self.assertEqual(
        f'torch-eager-flux2-klein-4b-{_SIZE}x{_SIZE}-t256-test-none',
        plan['config_id'],
    )
    self.assertEqual(12, len(plan['schedule']))
    self.assertEqual(
        {
            'index': 11,
            'kind': 'timed',
            'seed': 11,
            'prompt_index': 3,
            'latent_slice': 11,
        },
        plan['schedule'][11],
    )
    self.assertEqual('warmup', plan['schedule'][1]['kind'])
    self.assertEqual(self.model_dir, plan['inputs']['model']['model_dir'])
    self.assertEqual(self.latents_path, plan['inputs']['latents']['path'])
    self.assertEqual(
        t2i_protocol.sha256_file(self.latents_path),
        plan['inputs']['latents']['sha256'],
    )
    self.assertEqual([16, 128, 2, 2], plan['inputs']['latents']['shape'])
    self.assertEqual(
        t2i_protocol.PROMPTS_SHA256, plan['inputs']['prompts']['sha256']
    )
    self.assertEqual('none', plan['config']['cache_state'])
    self.assertEqual('bf16', plan['config']['precision']['transformer'])
    self.assertEqual([], plan['warnings'])
    self.assertEqual(before, sorted(os.listdir(self.tmp)))
    self.assertEqual([], self.backends)

  def test_dry_run_of_a_trt_mode(self):
    argv = self.trt_argv('trt_demo', '--dry_run', '--variant', 'v1')
    status, stdout, _ = self.run_main(argv)
    self.assertEqual(0, status)
    plan = json.loads(stdout)
    self.assertEqual(
        f'torch-trt_demo-v1-flux2-klein-4b-{_SIZE}x{_SIZE}-t256-test-cold',
        plan['config_id'],
    )
    self.assertEqual('fp8+bf16', plan['config']['precision']['transformer'])
    self.assertEqual('bf16', plan['config']['precision']['vae'])
    self.assertEqual(
        'torch-tensorrt-rtx', plan['config']['accelerator']['transformer']
    )
    self.assertEqual(
        'pytorch-eager', plan['config']['accelerator']['text_encoder']
    )
    settings = plan['config']['settings']
    self.assertIs(settings['engine_cache'], False)
    self.assertIs(settings['runtime_cache'], True)
    self.assertEqual('disabled', settings['weight_streaming_budget'])
    self.assertEqual(
        self.fp8_checkpoint, plan['inputs']['model']['fp8_checkpoint']
    )
    self.assertFalse(os.path.exists(self.cache_dir))

  def assert_preflight_failure(self, argv, message_regex: str):
    status, stdout, stderr = self.run_main(argv)
    self.assertEqual(3, status, stderr)
    self.assertRegex(stderr, message_regex)
    self.assertEqual('', stdout)
    self.assertFalse(os.path.exists(self.out_dir))

  def test_missing_latent_file(self):
    os.remove(self.latents_path)
    self.assert_preflight_failure(
        self.eager_argv('--dry_run'),
        r'init_latents_h32_w32_k16\.npy: latent file not found',
    )

  def test_k_smaller_than_the_image_count(self):
    self.assert_preflight_failure(
        self.eager_argv('--dry_run', '--num_timed', '15'),
        r'K is 16 slices, but 17 are needed',
    )

  def test_latent_shape_of_another_resolution(self):
    other = t2i_testing.write_latents(
        os.path.join(self.tmp, 'other'), 64, 64, 16
    )
    argv = self.eager_argv('--dry_run')
    position = argv.index('--latents_dir')
    argv[position : position + 2] = ['--latents_file', other]
    self.assert_preflight_failure(
        argv, r'grid size is \(4, 4\), expected \(2, 2\) for 32x32 images'
    )

  def test_latent_file_that_differs_from_its_manifest(self):
    with open(self.latents_path, 'r+b') as f:
      f.seek(-1, os.SEEK_END)
      last = f.read(1)
      f.seek(-1, os.SEEK_END)
      f.write(bytes((last[0] ^ 1,)))
    self.assert_preflight_failure(
        self.eager_argv('--dry_run'), r'sha256 .* differs from the manifest'
    )

  def test_latents_dir_without_manifest(self):
    os.remove(os.path.join(self.latents_dir, 'latents_manifest.json'))
    self.assert_preflight_failure(
        self.eager_argv('--dry_run'), r'no latents_manifest\.json'
    )
    # A single file given by path is accepted, with a warning.
    argv = self.eager_argv('--dry_run')
    position = argv.index('--latents_dir')
    argv[position : position + 2] = ['--latents_file', self.latents_path]
    status, stdout, _ = self.run_main(argv)
    self.assertEqual(0, status)
    self.assertEqual(
        ['LATENTS_MANIFEST_MISSING'], json.loads(stdout)['warnings']
    )

  def test_nv_pipeline_with_another_sha256(self):
    argv = self.trt_argv('trt_fp16', '--dry_run')
    argv.remove('--allow_unpinned_nv_demo')
    stub_sha256 = hashlib.sha256(_STUB_NV_MODULE.encode('utf-8')).hexdigest()
    self.assert_preflight_failure(
        argv,
        rf'flux2_pipeline\.py: sha256 {stub_sha256} is not the pinned'
        rf' {bench_torch.NV_PIPELINE_SHA256}',
    )
    status, stdout, _ = self.run_main(self.trt_argv('trt_fp16', '--dry_run'))
    self.assertEqual(0, status)
    plan = json.loads(stdout)
    external = plan['inputs']['external_code']
    self.assertIs(external['pinned'], False)
    self.assertEqual(stub_sha256, external['flux2_pipeline_sha256'])
    self.assertEqual(self.nv_demo_dir, external['nv_demo_dir'])
    self.assertEqual(['NV_DEMO_UNPINNED'], plan['warnings'])

  def test_missing_nv_pipeline_and_missing_model_index(self):
    os.remove(os.path.join(self.nv_demo_dir, 'flux2_pipeline.py'))
    self.assert_preflight_failure(
        self.trt_argv('trt_fp16', '--dry_run'),
        r'flux2_pipeline\.py: not found in --nv_demo_dir',
    )
    os.remove(os.path.join(self.model_dir, 'model_index.json'))
    self.assert_preflight_failure(
        self.eager_argv('--dry_run'), r'model_index\.json: not found'
    )

  def test_warm_run_needs_an_existing_cache_directory(self):
    self.assert_preflight_failure(
        self.trt_argv('trt_fp16', '--dry_run', '--cache_state', 'warm'),
        r'a warm run needs the cache directory',
    )

  def test_flux3_dry_run_and_model_step_counts(self):
    # X4
    minimal_dir = os.path.join(self.tmp, 'flux3 minimal')
    self._touch(os.path.join(minimal_dir, 'modular_model_index.json'))
    argv = self.flux3_argv('eager', '--dry_run')
    argv[argv.index('--model_dir') + 1] = minimal_dir
    status, stdout, stderr = self.run_main(argv)
    self.assertEqual(0, status, stderr)
    plan = json.loads(stdout)
    self.assertEqual(16, plan['config']['steps'])
    self.assertIsNone(plan['config']['guidance_scale'])
    self.assertEqual('removed', plan['config']['settings']['prompt_upsampler'])
    self.assertIn('-flux3-image-klein-', plan['config_id'])
    self.assertIn('-t80-', plan['config_id'])
    self.assertFalse(os.path.exists(self.out_dir))
    for name, spec in bench_torch.MODELS.items():
      self.assertEqual(t2i_timing.formal_steps(name), spec.steps)

  def test_flux3_preflight_checks_and_fp8_override(self):
    # X6
    wrong_layout = os.path.join(self.tmp, 'flux3 wrong')
    self._touch(os.path.join(wrong_layout, 'model_index.json'))
    argv = self.flux3_argv('eager', '--dry_run')
    argv[argv.index('--model_dir') + 1] = wrong_layout
    self.assert_preflight_failure(argv, r'modular_model_index\.json: not found')

    os.remove(self.flux3_fp8_checkpoint)
    self.assert_preflight_failure(
        self.flux3_argv('eager_fp8', '--dry_run'),
        r'variants/fp8r/model\.safetensors: FP8 checkpoint not found',
    )

    # --fp8_checkpoint overrides the default location.
    override = os.path.join(self.tmp, 'custom_fp8r.safetensors')
    self._touch(override)
    status, stdout, stderr = self.run_main(
        self.flux3_argv('eager_fp8', '--dry_run', '--fp8_checkpoint', override)
    )
    self.assertEqual(0, status, stderr)
    plan = json.loads(stdout)
    self.assertEqual(override, plan['inputs']['model']['fp8_checkpoint'])
    self.assertEqual('fp8r+bf16', plan['config']['precision']['transformer'])
    self.assertEqual(
        'pytorch-eager', plan['config']['accelerator']['transformer']
    )

    os.remove(os.path.join(self.flux3_model_dir, 'transformer', 'config.json'))
    self.assert_preflight_failure(
        self.flux3_argv('eager_fp8', '--dry_run', '--fp8_checkpoint', override),
        r'transformer/config\.json: transformer config not found',
    )

  def test_prompt_file_that_is_not_the_canonical_one(self):
    prompts = os.path.join(self.tmp, 'prompts.txt')
    self._touch(prompts, ''.join(f'Prompt {c}\n' for c in 'abcdefgh'))
    status, stdout, _ = self.run_main(
        self.eager_argv('--dry_run', '--prompts', prompts)
    )
    self.assertEqual(0, status)
    self.assertEqual(['PROMPTS_NOT_CANONICAL'], json.loads(stdout)['warnings'])
    self._touch(prompts, 'only one line\n')
    self.assert_preflight_failure(
        self.eager_argv('--dry_run', '--prompts', prompts),
        r'expected 8 prompts, found 1',
    )


class FullRunTest(BenchTorchTestCase):

  def test_formal_run_with_the_fake_backend(self):
    status, stdout, stderr = self.run_main(self.eager_argv())
    self.assertEqual(0, status, stderr)
    result_path = os.path.join(self.out_dir, 'result.json')
    self.assertEqual(f'RESULT {result_path} status=ok exit=0\n', stdout)
    result = t2i_result.load_result(result_path)  # Validates.
    self.assertEqual('ok', result['status'])
    self.assertIsNone(result['error'])
    self.assertTrue(result['summary']['formal'], result['summary'])
    self.assertEqual([], result['summary']['violations'])
    self.assertEqual(10, result['summary']['n_timed'])

    self.assertEqual(1, len(self.backends))
    backend = self.backends[0]
    self.assertEqual(1, backend.init_calls)
    self.assertTrue(backend.closed)
    prompts = t2i_protocol.load_prompts(t2i_testing.PROMPTS_PATH)
    self.assertEqual(12, len(result['images']))
    header = t2i_protocol.read_npy_header(self.latents_path)
    for index, image in enumerate(result['images']):
      timing = _FakeBackend.timing(index)
      self.assertEqual(index, image['index'])
      self.assertEqual('warmup' if index < 2 else 'timed', image['kind'])
      self.assertEqual(index, image['seed'])
      self.assertEqual(index % 8, image['prompt_index'])
      self.assertEqual(index, image['latent_slice'])
      self.assertEqual(timing.text_encode_ms, image['text_encode_ms'])
      self.assertEqual(list(timing.denoise_step_ms), image['denoise_step_ms'])
      self.assertEqual(timing.vae_decode_ms, image['vae_decode_ms'])
      self.assertEqual(timing.total_ms, image['total_ms'])
      self.assertEqual(0.25, image['postprocess_ms'])
      self.assertFalse(image['degenerate'])
      # The backend got the prompt and the latent slice of the schedule.
      self.assertEqual(prompts[index % 8], backend.prompts[index])
      self.assertEqual(
          hashlib.sha256(prompts[index % 8].encode()).hexdigest(),
          image['prompt_sha256'],
      )
      self.assertEqual(
          t2i_protocol.read_npy_f4_slice(self.latents_path, header, index),
          backend.latents[index],
      )
      self.assertEqual(
          t2i_testing.latent_value(index, 5), backend.latents[index][5]
      )
      # The PNG holds exactly the image the backend returned.
      self.assertEqual(f'images/img_{index:03d}.png', image['png'])
      png_path = os.path.join(self.out_dir, image['png'])
      expected = np.random.default_rng(index).integers(
          0, 256, (_SIZE, _SIZE, 3), dtype=np.uint8
      )
      with Image.open(png_path) as png:
        self.assertEqual('PNG', png.format)
        np.testing.assert_array_equal(expected, np.asarray(png))
      self.assertEqual(t2i_protocol.sha256_file(png_path), image['png_sha256'])
      self.assertAlmostEqual(
          float(expected.mean()), image['pixel_stats']['mean']
      )
      self.assertAlmostEqual(float(expected.std()), image['pixel_stats']['std'])
      self.assertTrue(image['pixel_stats']['finite'])
    self.assertEqual(
        [f'img_{index:03d}.png' for index in range(12)],
        sorted(os.listdir(os.path.join(self.out_dir, 'images'))),
    )
    # The summary is the statistic of the timed images only.
    timed_totals = [_FakeBackend.timing(i).total_ms for i in range(2, 12)]
    self.assertEqual(
        statistics.median(timed_totals), result['summary']['e2e_ms']['median']
    )
    self.assertEqual(max(timed_totals), result['summary']['e2e_ms']['max'])

    self.assertEqual('eager', result['config']['mode'])
    self.assertEqual('none', result['config']['cache_state'])
    self.assertIsNone(result['cache'])
    self.assertEqual(
        {
            'import_ms': 100.0,
            'load_ms': 200.0,
            'other_ms': 1.0,
            'trt_engine_modules': 0,
        },
        {
            key: result['init'][key]
            for key in (
                'import_ms',
                'load_ms',
                'other_ms',
                'trt_engine_modules',
            )
        },
    )
    self.assertGreaterEqual(result['init']['total_ms'], 0.0)
    self.assertIsNone(result['init']['compile_ms'])
    self.assertIsInstance(result['software']['loaded_libs'], list)
    self.assertEqual(1, result['run']['attempt'])
    self.assertEqual('bench_torch.py', result['run']['script'])
    self.assertEqual(self.eager_argv(), result['run']['argv'])

    vram = result['vram']
    self.assertEqual('nvidia-smi', vram['method'])
    self.assertTrue(vram['rate_ok'])
    self.assertEqual(1000, vram['idle_mib'])
    self.assertEqual([os.getpid()], vram['tracked_pids'])
    self.assertEqual(15190.5, vram['torch_max_memory_allocated_mib'])
    self.assertEqual('vram_samples.csv', vram['samples_csv'])
    self.assertEqual('vram_process_samples.csv', vram['process_samples_csv'])
    with open(os.path.join(self.out_dir, 'vram_samples.csv')) as f:
      self.assertEqual(vram['n_samples'] + 1, len(f.read().splitlines()))
    self.assertTrue(
        os.path.isfile(os.path.join(self.out_dir, 'vram_process_samples.csv'))
    )
    self.assertEqual('Fake GPU 9000', result['gpu']['name'])
    self.assertEqual([], result['gpu']['start']['compute_apps'])
    self.assertEqual([], result['warnings'])
    self.assertTrue(os.path.isfile(os.path.join(self.out_dir, 'run.log')))
    self.assertFalse(os.path.exists(os.path.join(self.out_dir, 'console.log')))

  def test_second_invocation_is_already_complete(self):
    self.assertEqual(0, self.run_main(self.eager_argv())[0])
    before = self.result()
    status, stdout, _ = self.run_main(self.eager_argv())
    self.assertEqual(0, status)
    self.assertEqual(f'ALREADY_COMPLETE {self.out_dir}\n', stdout)
    self.assertEqual(1, len(self.backends))  # No second backend was built.
    self.assertEqual(before, self.result())
    self.assertFalse(os.path.exists(os.path.join(self.out_dir, 'attempts')))

  def test_run_directory_of_another_configuration_is_refused(self):
    self.assertEqual(0, self.run_main(self.eager_argv())[0])
    status, _, stderr = self.run_main(self.eager_argv('--env_name', 'other'))
    self.assertEqual(3, status)
    self.assertIn('another configuration', stderr)
    self.assertEqual(1, len(self.backends))
    # --force archives the finished run and runs again.
    status, _, stderr = self.run_main(
        self.eager_argv('--env_name', 'other', '--force')
    )
    self.assertEqual(0, status, stderr)
    self.assertEqual('other', self.result()['config']['env_name'])
    self.assertEqual(2, self.result()['run']['attempt'])
    archived = self.result(
        os.path.join(self.out_dir, 'attempts', 'attempt_001')
    )
    self.assertEqual('test', archived['config']['env_name'])

  def test_init_failure(self):
    status, stdout, _ = self.run_main(
        self.eager_argv(), self.fake_factory(fail_init=True)
    )
    self.assertEqual(4, status)
    self.assertIn('status=failed exit=4', stdout)
    result = self.result()
    self.assertEqual([], t2i_result.validate(result))
    self.assertEqual('failed', result['status'])
    self.assertEqual('init', result['error']['phase'])
    self.assertEqual('RuntimeError', result['error']['type'])
    self.assertEqual('cannot load the model', result['error']['message'])
    self.assertIn('Traceback', result['error']['traceback'])
    self.assertEqual([], result['images'])
    self.assertEqual('nvidia-smi', result['vram']['method'])

  def _recorded_samplers(self) -> list[t2i_vram.NvidiaSmiSampler]:
    """Makes bench_torch record the samplers it creates."""
    samplers = []

    class RecordingSampler(t2i_vram.NvidiaSmiSampler):

      def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        samplers.append(self)

    self.enterContext(
        mock.patch.object(
            bench_torch.t2i_vram, 'NvidiaSmiSampler', RecordingSampler
        )
    )
    return samplers

  def assert_sampler_children_are_gone(self, samplers):
    (sampler,) = samplers
    self.assertEqual(2, len(sampler.child_pids))
    for pid in sampler.child_pids:
      with self.assertRaises(ProcessLookupError):
        os.kill(pid, 0)

  def test_init_and_allocator_statistics_both_fail(self):
    samplers = self._recorded_samplers()
    status, stdout, _ = self.run_main(
        self.eager_argv(),
        self.fake_factory(fail_init=True, fail_memory_stats=True),
    )
    self.assertEqual(4, status)
    self.assertIn('status=failed exit=4', stdout)
    result = self.result()
    self.assertEqual([], t2i_result.validate(result))
    self.assertEqual('init', result['error']['phase'])
    self.assertEqual('cannot load the model', result['error']['message'])
    self.assertEqual(['FINALIZE_STEP_FAILED:memory_stats'], result['warnings'])
    self.assertRegex(
        result['run']['finished_utc'], r'^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$'
    )
    self.assert_sampler_children_are_gone(samplers)
    with open(os.path.join(self.out_dir, 'vram_samples.csv')) as f:
      self.assertEqual(result['vram']['n_samples'] + 1, len(f.readlines()))
    self.assertEqual('nvidia-smi', result['vram']['method'])
    self.assertIsNone(result['vram']['torch_max_memory_allocated_mib'])
    self.assertTrue(self.backends[0].closed)

  def test_teardown_failures_do_not_spoil_a_successful_run(self):
    samplers = self._recorded_samplers()
    status, stdout, stderr = self.run_main(
        self.eager_argv(),
        self.fake_factory(fail_memory_stats=True, fail_close=True),
    )
    self.assertEqual(0, status, stderr)
    self.assertIn('status=ok exit=0', stdout)
    result = t2i_result.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertEqual(
        ['FINALIZE_STEP_FAILED:memory_stats', 'FINALIZE_STEP_FAILED:close'],
        result['warnings'],
    )
    self.assertTrue(result['summary']['formal'])
    self.assertEqual(12, len(result['images']))
    self.assert_sampler_children_are_gone(samplers)

  def test_sampler_stops_even_if_the_vram_files_cannot_be_written(self):
    samplers = self._recorded_samplers()
    with mock.patch.object(
        bench_torch.t2i_vram,
        'write_csv',
        autospec=True,
        side_effect=OSError('disk full'),
    ):
      status, _, _ = self.run_main(self.eager_argv())
    self.assertEqual(1, status)
    result = self.result()
    self.assertEqual([], t2i_result.validate(result))
    self.assertEqual('failed', result['status'])
    self.assertEqual('finalize', result['error']['phase'])
    self.assertEqual('disk full', result['error']['message'])
    self.assertIsNotNone(result['run']['finished_utc'])
    self.assert_sampler_children_are_gone(samplers)

  def test_failure_at_image_5_then_the_attempt_is_archived(self):
    status, _, _ = self.run_main(
        self.eager_argv(), self.fake_factory(fail_at=5)
    )
    self.assertEqual(5, status)
    result = self.result()
    self.assertEqual([], t2i_result.validate(result))
    self.assertEqual('failed', result['status'])
    self.assertEqual('generate', result['error']['phase'])
    self.assertEqual('out of memory at image 5', result['error']['message'])
    self.assertEqual([0, 1, 2, 3, 4], [i['index'] for i in result['images']])
    self.assertEqual(3, result['summary']['n_timed'])
    self.assertFalse(result['summary']['formal'])
    failed_files = sorted(os.listdir(self.out_dir))

    status, _, stderr = self.run_main(self.eager_argv())
    self.assertEqual(0, status, stderr)
    self.assertEqual('ok', self.result()['status'])
    self.assertEqual(2, self.result()['run']['attempt'])
    attempt_dir = os.path.join(self.out_dir, 'attempts', 'attempt_001')
    self.assertEqual(
        [name for name in failed_files if name != '.t2i_run'],
        sorted(os.listdir(attempt_dir)),
    )
    self.assertEqual(result, self.result(attempt_dir))
    self.assertEqual(5, len(os.listdir(os.path.join(attempt_dir, 'images'))))

  def test_constant_image_is_degenerate(self):
    status, _, _ = self.run_main(
        self.eager_argv(), self.fake_factory(constant_image=True)
    )
    self.assertEqual(5, status)
    result = self.result()
    self.assertEqual([], t2i_result.validate(result))
    self.assertEqual('failed', result['status'])
    self.assertEqual('generate', result['error']['phase'])
    self.assertEqual('DegenerateImageError', result['error']['type'])
    self.assertEqual(1, len(result['images']))
    self.assertTrue(result['images'][0]['degenerate'])
    self.assertEqual(0.0, result['images'][0]['pixel_stats']['std'])
    self.assertIn('DEGENERATE_IMAGE', result['summary']['violations'])
    self.assertTrue(
        os.path.isfile(os.path.join(self.out_dir, 'images', 'img_000.png'))
    )

  def test_single_image_run_is_informal(self):
    status, _, stderr = self.run_main(
        self.eager_argv('--num_warmup', '0', '--num_timed', '1')
    )
    self.assertEqual(0, status, stderr)
    result = t2i_result.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertEqual('ok', result['status'])
    self.assertEqual(1, len(result['images']))
    self.assertEqual('timed', result['images'][0]['kind'])
    self.assertFalse(result['summary']['formal'])
    self.assertEqual(
        ['NUM_WARMUP_LT_2', 'NUM_TIMED_LT_10'], result['summary']['violations']
    )

  def test_without_nvidia_smi_the_run_succeeds_informally(self):
    argv = self.eager_argv()
    position = argv.index('--nvidia_smi_cmd')
    end = argv.index('--vram_interval_ms')
    argv[position:end] = [
        '--nvidia_smi_cmd',
        os.path.join(self.tmp, 'no-such-nvidia-smi'),
    ]
    status, _, stderr = self.run_main(argv)
    self.assertEqual(0, status, stderr)
    result = t2i_result.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertEqual('unavailable', result['vram']['method'])
    self.assertEqual(['VRAM_UNAVAILABLE'], result['summary']['violations'])
    self.assertIsNone(result['gpu']['name'])
    self.assertEqual(12, len(result['images']))

  def test_flux3_formal_and_wrong_steps_runs_with_fake_backend(self):
    # X7
    status, _, stderr = self.run_main(self.flux3_argv('eager'))
    self.assertEqual(0, status, stderr)
    result = t2i_result.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertEqual('ok', result['status'])
    self.assertTrue(result['summary']['formal'], result['summary'])
    self.assertEqual([], result['summary']['violations'])
    self.assertEqual(12, len(result['images']))
    for image in result['images']:
      self.assertEqual(16, len(image['denoise_step_ms']))

    informal_dir = os.path.join(self.tmp, 'runs', 'f3_steps4')
    argv = self.flux3_argv('eager', '--steps', '4')
    argv[argv.index('--out_dir') + 1] = informal_dir
    status, _, stderr = self.run_main(argv)
    self.assertEqual(0, status, stderr)
    informal = t2i_result.load_result(os.path.join(informal_dir, 'result.json'))
    self.assertEqual('ok', informal['status'])
    self.assertFalse(informal['summary']['formal'])
    self.assertEqual(['STEPS_NOT_16'], informal['summary']['violations'])
    for image in informal['images']:
      self.assertEqual(4, len(image['denoise_step_ms']))


class CacheAndEnvironmentTest(BenchTorchTestCase):

  def test_pin_environment_for_eager(self):
    pinned = bench_torch.pin_environment('/models/hf home', None)
    self.assertEqual('1', os.environ['HF_HUB_OFFLINE'])
    self.assertEqual('1', os.environ['TRANSFORMERS_OFFLINE'])
    self.assertEqual('/models/hf home', os.environ['HF_HOME'])
    self.assertEqual(
        {'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_HOME'}, set(pinned)
    )

  def test_pin_environment_moves_the_temporary_directory_for_trt(self):
    tempfile.gettempdir()  # Python has cached another directory by now.
    pinned = bench_torch.pin_environment('/models/hf', self.cache_dir)
    self.assertEqual('1', os.environ['HF_HUB_OFFLINE'])
    self.assertEqual(os.path.join(self.cache_dir, 'tmp'), tempfile.gettempdir())
    with tempfile.NamedTemporaryFile() as f:
      self.assertEqual(
          os.path.join(self.cache_dir, 'tmp'), os.path.dirname(f.name)
      )
    self.assertEqual(
        os.path.join(self.cache_dir, 'cuda_compute_cache'),
        os.environ['CUDA_CACHE_PATH'],
    )
    self.assertTrue(os.path.isdir(os.environ['CUDA_CACHE_PATH']))
    self.assertEqual(os.environ['TMPDIR'], pinned['TMPDIR'])

  def test_cold_then_warm_trt_run_with_the_fake_backend(self):
    engine = os.path.join(self.cache_dir, 'nv', 'runtime.cache')
    cold_dir = os.path.join(self.tmp, 'runs', 'cold')
    warm_dir = os.path.join(self.tmp, 'runs', 'warm')
    argv = self.trt_argv('trt_fp16')
    argv[argv.index('--out_dir') + 1] = cold_dir
    status, _, stderr = self.run_main(
        argv, self.fake_factory(cache_file=engine)
    )
    self.assertEqual(0, status, stderr)
    cold = t2i_result.load_result(os.path.join(cold_dir, 'result.json'))
    self.assertEqual(
        f'torch-trt_fp16-flux2-klein-4b-{_SIZE}x{_SIZE}-t256-test-cold',
        cold['run']['config_id'],
    )
    self.assertEqual('cold', cold['cache']['state'])
    self.assertEqual(self.cache_dir, cold['cache']['dir'])
    self.assertEqual([], cold['cache']['files_before'])
    self.assertEqual(
        [{'path': os.path.join('nv', 'runtime.cache'), 'bytes': 12}],
        cold['cache']['files_after'],
    )
    environment = cold['config']['settings']['environment']
    self.assertEqual('1', environment['HF_HUB_OFFLINE'])
    self.assertEqual(os.path.join(self.cache_dir, 'tmp'), environment['TMPDIR'])
    self.assertEqual(os.path.join(cold_dir, 'hf_home'), environment['HF_HOME'])
    with open(os.path.join(self.cache_dir, '.t2i_cache')) as f:
      self.assertEqual(
          f'torch-trt_fp16-flux2-klein-4b-{_SIZE}x{_SIZE}-t256-test\n',
          f.read(),
      )

    argv = self.trt_argv('trt_fp16', '--cache_state', 'warm')
    argv[argv.index('--out_dir') + 1] = warm_dir
    status, _, stderr = self.run_main(argv)
    self.assertEqual(0, status, stderr)
    warm = t2i_result.load_result(os.path.join(warm_dir, 'result.json'))
    self.assertEqual('warm', warm['cache']['state'])
    self.assertEqual(
        [{'path': os.path.join('nv', 'runtime.cache'), 'bytes': 12}],
        warm['cache']['files_before'],
    )

  def test_warm_run_on_the_cache_of_another_configuration(self):
    argv = self.trt_argv('trt_fp16')
    argv[argv.index('--out_dir') + 1] = os.path.join(self.tmp, 'runs', 'cold')
    engine = os.path.join(self.cache_dir, 'nv', 'runtime.cache')
    self.assertEqual(
        0, self.run_main(argv, self.fake_factory(cache_file=engine))[0]
    )
    argv = self.trt_argv(
        'trt_fp16', '--cache_state', 'warm', '--env_name', 'ea'
    )
    status, stdout, _ = self.run_main(argv)
    self.assertEqual(3, status)
    self.assertIn('status=failed exit=3', stdout)
    result = self.result()
    self.assertEqual([], t2i_result.validate(result))
    self.assertEqual('preflight', result['error']['phase'])
    self.assertRegex(
        result['error']['message'],
        r"belongs to 'torch-trt_fp16-.*-test', but this run is"
        r" 'torch-trt_fp16-.*-ea'",
    )
    self.assertEqual(1, len(self.backends))  # The warm run built none.
    self.assertTrue(os.path.isfile(engine))


class HfHomeTest(BenchTorchTestCase):

  def setUp(self):
    super().setUp()
    self.hf_home = os.path.join(self.tmp, 'hf home')
    hub = os.path.join(self.hf_home, 'hub')
    self.base_repo = os.path.join(
        hub, 'models--black-forest-labs--FLUX.2-klein-4B'
    )
    self.fp8_repo = os.path.join(
        hub, 'models--black-forest-labs--FLUX.2-klein-4b-fp8'
    )
    self.base_snapshot = os.path.join(self.base_repo, 'snapshots', 'rev1')
    self.fp8_snapshot = os.path.join(self.fp8_repo, 'snapshots', 'rev9')
    self._touch(os.path.join(self.base_snapshot, 'model_index.json'))
    self._touch(
        os.path.join(self.base_repo, 'snapshots', 'rev0', 'model_index.json')
    )
    self._touch(os.path.join(self.base_repo, 'refs', 'main'), 'rev1\n')
    self.fp8_file = os.path.join(
        self.fp8_snapshot, 'flux-2-klein-4b-fp8.safetensors'
    )
    self._touch(self.fp8_file)

  def hf_argv(self, mode: str, *extra: str) -> list[str]:
    argv = (
        self.eager_argv('--dry_run', *extra)
        if mode == 'eager'
        else self.trt_argv(mode, '--dry_run', *extra)
    )
    position = argv.index('--model_dir')
    argv[position : position + 2] = ['--hf_home', self.hf_home]
    if '--fp8_checkpoint' in argv and '--fp8_checkpoint' not in extra:
      position = argv.index('--fp8_checkpoint')
      del argv[position : position + 2]
    return argv

  def test_snapshot_through_refs_main_and_fp8_file_in_its_snapshot(self):
    status, stdout, stderr = self.run_main(self.hf_argv('trt_demo'))
    self.assertEqual(0, status, stderr)
    model = json.loads(stdout)['inputs']['model']
    self.assertEqual(self.base_snapshot, model['model_dir'])
    self.assertEqual(self.fp8_file, model['fp8_checkpoint'])
    self.assertEqual(self.hf_home, model['hf_home'])
    self.assertEqual(
        self.base_snapshot,
        bench_torch.resolve_hf_snapshot(
            self.hf_home, 'black-forest-labs/FLUX.2-klein-4B'
        ),
    )

  def test_single_snapshot_without_refs_main(self):
    # The FP8 repository has no refs/main and exactly one snapshot.
    self.assertEqual(
        self.fp8_snapshot,
        bench_torch.resolve_hf_snapshot(
            self.hf_home, 'black-forest-labs/FLUX.2-klein-4b-fp8'
        ),
    )

  def test_eager_does_not_need_the_fp8_repository(self):
    os.remove(self.fp8_file)
    status, stdout, stderr = self.run_main(self.hf_argv('eager'))
    self.assertEqual(0, status, stderr)
    self.assertIsNone(json.loads(stdout)['inputs']['model']['fp8_checkpoint'])

  def assert_exit_3(self, argv, message: str):
    status, _, stderr = self.run_main(argv)
    self.assertEqual(3, status)
    self.assertIn(message, stderr)

  def test_missing_repository(self):
    os.rename(self.base_repo, self.base_repo + '.away')
    self.assert_exit_3(self.hf_argv('eager'), f'{self.base_repo}: repository')

  def test_missing_refs_main_with_two_snapshots(self):
    refs_main = os.path.join(self.base_repo, 'refs', 'main')
    os.remove(refs_main)
    self.assert_exit_3(self.hf_argv('eager'), f'{refs_main}: missing, and')
    self.assert_exit_3(self.hf_argv('eager'), 'holds 2 snapshots')

  def test_refs_main_that_does_not_name_a_revision(self):
    refs_main = os.path.join(self.base_repo, 'refs', 'main')
    for content in ('', '  \n', 'rev1/..', '..', '.', '/abs/path'):
      with self.subTest(content=content):
        self._touch(refs_main, content)
        self.assert_exit_3(
            self.hf_argv('eager'), f'{refs_main}: holds {content.strip()!r}'
        )
    self._touch(refs_main, 'no-such-revision')
    self.assert_exit_3(
        self.hf_argv('eager'),
        os.path.join(self.base_repo, 'snapshots', 'no-such-revision')
        + ': snapshot directory not found',
    )

  def test_missing_fp8_file_for_trt_demo(self):
    os.remove(self.fp8_file)
    self.assert_exit_3(
        self.hf_argv('trt_demo'), f'{self.fp8_file}: FP8 checkpoint not found'
    )

  def test_model_dir_and_fp8_checkpoint_override_hf_home(self):
    argv = self.hf_argv(
        'trt_demo',
        '--model_dir', self.model_dir,
        '--fp8_checkpoint', self.fp8_checkpoint,
    )  # pyformat: disable
    status, stdout, stderr = self.run_main(argv)
    self.assertEqual(0, status, stderr)
    model = json.loads(stdout)['inputs']['model']
    self.assertEqual(self.model_dir, model['model_dir'])
    self.assertEqual(self.fp8_checkpoint, model['fp8_checkpoint'])


class LoadedLibsTest(unittest.TestCase):

  def test_read_loaded_libs_returns_the_distinct_matching_paths(self):
    maps = textwrap.dedent("""\
        55d0a0000000-55d0a0001000 r--p 00000000 fd:01 100  /usr/bin/python3.12
        7f0000000000-7f0000100000 r-xp 00000000 fd:01 200  /env/lib/tensorrt_rtx_libs/libtensorrt_rtx.so.1.6.1
        7f0000100000-7f0000200000 rw-p 00100000 fd:01 200  /env/lib/tensorrt_rtx_libs/libtensorrt_rtx.so.1.6.1
        7f0000300000-7f0000400000 r-xp 00000000 fd:01 201  /env/lib/torch_tensorrt/lib/libtorchtrt.so
        7f0000500000-7f0000600000 r-xp 00000000 fd:01 202  /env/lib/nvidia/cuda_runtime/lib/libcudart.so.12
        7f0000700000-7f0000800000 r-xp 00000000 fd:01 203  /env/lib/nvidia/cublas/lib/libcublas.so.12
        7f0000900000-7f0000a00000 r-xp 00000000 fd:01 204  /env/lib/nvidia/cudnn/lib/libcudnn_ops.so.9
        7f0000b00000-7f0000c00000 r-xp 00000000 fd:01 205  /env/lib/torch/lib/libtorch_cuda.so
        7f0000d00000-7f0000e00000 r-xp 00000000 fd:01 206  /sdk dir/TensorRT-RTX-1.8.1.40/lib/libtensorrt_rtx.so.1.8.1
        7f0000f00000-7f0001000000 rw-p 00000000 00:00 0    [heap]
        7f0001100000-7f0001200000 rw-p 00000000 00:00 0
        7ffc00000000-7ffc00021000 rw-p 00000000 00:00 0    [stack]
        """)
    self.assertEqual(
        [
            '/env/lib/nvidia/cublas/lib/libcublas.so.12',
            '/env/lib/nvidia/cuda_runtime/lib/libcudart.so.12',
            '/env/lib/nvidia/cudnn/lib/libcudnn_ops.so.9',
            '/env/lib/tensorrt_rtx_libs/libtensorrt_rtx.so.1.6.1',
            '/env/lib/torch_tensorrt/lib/libtorchtrt.so',
            '/sdk dir/TensorRT-RTX-1.8.1.40/lib/libtensorrt_rtx.so.1.8.1',
        ],
        bench_torch.read_loaded_libs(maps),
    )

  def test_no_gpu_libraries(self):
    self.assertEqual([], bench_torch.read_loaded_libs(''))
    self.assertEqual(
        [],
        bench_torch.read_loaded_libs(
            '7f00-7f01 r-xp 00000000 fd:01 9  /usr/lib/libc.so.6\n'
        ),
    )


class SharedGpuTest(BenchTorchTestCase):

  def setUp(self):
    super().setUp()
    # A GPU that stays busy is waited for; not for 30 s in a test.
    self.enterContext(mock.patch.object(t2i_vram, 'IDLE_SETTLE_TIMEOUT_S', 0.5))

  def run_with(self, environment: dict[str, str], *extra: str):
    with mock.patch.dict(os.environ, environment):
      return self.run_main(self.eager_argv(*extra))

  def test_another_process_at_0_percent_is_only_a_note(self):
    environment = {
        'FAKE_NVIDIA_SMI_APPS': '77:other job:386',
        'FAKE_NVIDIA_SMI_UTILIZATION': '0',
    }
    for extra in ((), ('--strict_gpu_idle', '--force')):
      with self.subTest(extra=extra):
        status, _, stderr = self.run_with(environment, *extra)
        self.assertEqual(0, status, stderr)
        result = t2i_result.load_result(
            os.path.join(self.out_dir, 'result.json')
        )
        self.assertEqual(['GPU_SHARED'], result['warnings'])
        self.assertTrue(result['summary']['formal'])
        self.assertEqual(
            [{'pid': 77, 'process_name': 'other job', 'used_memory_mib': 386}],
            result['gpu']['start']['compute_apps'],
        )
        self.assertEqual(0, result['vram']['idle_utilization_pct_max'])
        self.assertEqual(386, result['vram']['others_min_mib'])
        self.assertEqual(386, result['vram']['others_max_mib'])

  def test_busy_gpu_is_a_warning(self):
    status, _, stderr = self.run_with({'FAKE_NVIDIA_SMI_UTILIZATION': '50'})
    self.assertEqual(0, status, stderr)
    result = self.result()
    self.assertEqual(['GPU_BUSY_AT_START'], result['warnings'])
    self.assertEqual(50, result['vram']['idle_utilization_pct_max'])

  def test_busy_gpu_fails_under_strict_gpu_idle(self):
    status, stdout, _ = self.run_with(
        {'FAKE_NVIDIA_SMI_UTILIZATION': '50'}, '--strict_gpu_idle'
    )
    self.assertEqual(3, status)
    self.assertIn('status=failed exit=3', stdout)
    result = self.result()
    self.assertEqual([], t2i_result.validate(result))
    self.assertEqual('preflight', result['error']['phase'])
    self.assertIn('utilization up to 50 %', result['error']['message'])
    self.assertEqual(['GPU_BUSY_AT_START'], result['warnings'])
    self.assertEqual([], self.backends)

  def test_tail_of_a_previous_run_is_waited_out(self):
    # What the device showed right after another run had exited: its
    # utilization and its memory in the first samples.
    environment = {
        'FAKE_NVIDIA_SMI_UTILIZATION': '83,83,63,63,0',
        'FAKE_NVIDIA_SMI_MEMORY_MIB': '9000,9000,5000,2000,1000',
    }
    # Settling takes 14 samples; give it all the time it needs.
    with mock.patch.object(t2i_vram, 'IDLE_SETTLE_TIMEOUT_S', 60.0):
      status, _, stderr = self.run_with(environment, '--strict_gpu_idle')
    self.assertEqual(0, status, stderr)
    result = t2i_result.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertEqual([], result['warnings'])
    vram = result['vram']
    self.assertEqual(0, vram['idle_utilization_pct_max'])
    self.assertEqual(1000, vram['idle_mib'])
    self.assertEqual(1000, vram['peak_mib'])
    self.assertEqual(0, vram['peak_minus_idle_mib'])
    self.assertEqual('nvidia-smi', vram['clock'])
    with open(os.path.join(self.out_dir, 'vram_samples.csv')) as f:
      rows = [line.rstrip('\n').split(',') for line in f][1:]
    self.assertEqual(
        [
            ['83', 'settle'],
            ['83', 'settle'],
            ['63', 'settle'],
            ['63', 'settle'],
        ],
        [row[3:] for row in rows[:4]],
    )
    self.assertEqual(['0', 'idle'], rows[4][3:])
    self.assertGreaterEqual(sum(row[4] == 'idle' for row in rows), 10)

  def test_utilization_at_the_threshold_is_not_busy(self):
    status, _, stderr = self.run_with(
        {'FAKE_NVIDIA_SMI_UTILIZATION': '10'}, '--strict_gpu_idle'
    )
    self.assertEqual(0, status, stderr)
    self.assertEqual([], self.result()['warnings'])

  def test_other_process_whose_memory_moves(self):
    status, _, stderr = self.run_with(
        {'FAKE_NVIDIA_SMI_APPS': '77:other job:386/1704'}
    )
    self.assertEqual(0, status, stderr)
    result = self.result()
    self.assertEqual(
        ['GPU_SHARED', 'GPU_SHARED_MEMORY_CHANGED'], result['warnings']
    )
    self.assertEqual(386, result['vram']['others_min_mib'])
    self.assertEqual(1704, result['vram']['others_max_mib'])

  def test_other_process_that_moves_64_mib_is_still_steady(self):
    status, _, stderr = self.run_with(
        {'FAKE_NVIDIA_SMI_APPS': '77:other job:386/450'}
    )
    self.assertEqual(0, status, stderr)
    self.assertEqual(['GPU_SHARED'], self.result()['warnings'])

  def test_own_process_is_not_another_process(self):
    status, _, stderr = self.run_with(
        {'FAKE_NVIDIA_SMI_APPS': f'{os.getpid()}:python3:100/15000'}
    )
    self.assertEqual(0, status, stderr)
    result = self.result()
    self.assertEqual([], result['warnings'])
    self.assertEqual(15000, result['vram']['process_peak_mib'])
    self.assertEqual(0, result['vram']['others_max_mib'])


class ConsoleCaptureTest(BenchTorchTestCase):

  def test_program_entry_captures_the_console(self):
    argv = self.eager_argv()
    factory = self.fake_factory()
    read_end, write_end = os.pipe()
    pid = os.fork()
    if pid == 0:
      status = 1
      try:
        os.close(read_end)
        os.dup2(write_end, 1)
        status = bench_torch.main(
            argv, capture_console=True, backend_factory=factory
        )
        os.write(2, b'native library line on fd 2\n')
      finally:
        os._exit(status)
    os.close(write_end)
    with os.fdopen(read_end, 'r') as pipe:
      real_stdout = pipe.read()
    _, wait_status = os.waitpid(pid, 0)
    self.assertEqual(0, os.waitstatus_to_exitcode(wait_status))
    result_path = os.path.join(self.out_dir, 'result.json')
    self.assertEqual(f'RESULT {result_path} status=ok exit=0\n', real_stdout)
    self.assertEqual('ok', t2i_result.load_result(result_path)['status'])
    with open(os.path.join(self.out_dir, 'console.log')) as f:
      console = f.read()
    self.assertIn('native library line on fd 2\n', console)
    # Log records go to stderr, which is now the console log.
    self.assertIn('image 11 (timed)', console)
    self.assertNotIn('RESULT', console)

  def test_no_capture_console_flag(self):
    argv = self.eager_argv('--no_capture_console')
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(
        io.StringIO()
    ):
      status = bench_torch.main(
          argv, capture_console=True, backend_factory=self.fake_factory()
      )
    self.assertEqual(0, status)
    self.assertFalse(os.path.exists(os.path.join(self.out_dir, 'console.log')))
    self.assertIn('status=ok exit=0', stdout.getvalue())


class _ScriptedClock:

  def __init__(self, times_s):
    self._times_s = list(times_s)
    self.events: list[str] = []

  def clock(self) -> float:
    self.events.append('clock')
    return self._times_s.pop(0)

  def sync(self) -> None:
    self.events.append('sync')


class _HookedTransformer:
  """Keeps forward pre-hooks the way torch.nn.Module does."""

  def __init__(self):
    self.hooks: dict[int, Any] = {}

  def register_forward_pre_hook(self, hook):
    key = len(self.hooks)
    self.hooks[key] = hook
    transformer = self

    class Handle:

      def remove(self):
        del transformer.hooks[key]

    return Handle()

  def __call__(self, *args):
    for hook in list(self.hooks.values()):
      hook(self, args)


class _FakePipeline:

  def __init__(self):
    self.transformer = _HookedTransformer()

  def __call__(self, steps: int, callback) -> list[Any]:
    returned = []
    for step in range(steps):
      self.transformer('hidden states')
      returned.append(callback(self, step, 1000 - step, {'latents': None}))
    return returned


class PipelinePhaseHooksTest(unittest.TestCase):

  def test_timing_matches_the_scripted_clock(self):
    pipe = _FakePipeline()
    # begin, first transformer call, 4 step ends, end.
    scripted = _ScriptedClock(
        [100.0, 100.5, 101.0, 101.25, 101.75, 102.0, 102.125]
    )
    hooks = bench_torch.PipelinePhaseHooks(
        pipe, steps=4, sync=scripted.sync, clock=scripted.clock
    )
    hooks.begin()
    returned = pipe(4, hooks.on_step_end)
    timing = hooks.end()
    self.assertEqual([{}, {}, {}, {}], returned)
    self.assertEqual(500.0, timing.text_encode_ms)
    self.assertEqual((500.0, 250.0, 500.0, 250.0), timing.denoise_step_ms)
    self.assertEqual(125.0, timing.vae_decode_ms)
    self.assertEqual(['sync', 'clock'] * 7, scripted.events)

  def test_several_images_and_calls_between_images(self):
    pipe = _FakePipeline()
    ticks = iter(float(tick) for tick in range(100))
    hooks = bench_torch.PipelinePhaseHooks(
        pipe, steps=2, sync=lambda: None, clock=lambda: next(ticks)
    )
    pipe.transformer('a call outside any image')  # Ignored.
    for _ in range(3):
      hooks.begin()
      pipe(2, hooks.on_step_end)
      timing = hooks.end()
      self.assertEqual(1000.0, timing.text_encode_ms)
      self.assertEqual((1000.0, 1000.0), timing.denoise_step_ms)
    with self.assertRaises(t2i_timing.ProtocolError):
      hooks.on_step_end(pipe, 0, 0, {})
    with self.assertRaises(t2i_timing.ProtocolError):
      hooks.end()

  def test_wrong_number_of_steps_is_an_error(self):
    pipe = _FakePipeline()
    hooks = bench_torch.PipelinePhaseHooks(pipe, steps=4, sync=lambda: None)
    hooks.begin()
    pipe(3, hooks.on_step_end)
    with self.assertRaisesRegex(t2i_timing.ProtocolError, '3 step ends'):
      hooks.end()

  def test_pre_hook_on_a_real_torch_module_fires_and_is_removed(self):
    pipe = types.SimpleNamespace(transformer=torch.nn.Linear(4, 4))
    scripted = _ScriptedClock([0.0, 2.0, 3.0, 7.0])
    hooks = bench_torch.PipelinePhaseHooks(
        pipe, steps=1, sync=scripted.sync, clock=scripted.clock
    )
    self.assertEqual(1, len(pipe.transformer._forward_pre_hooks))
    hooks.begin()
    output = pipe.transformer(torch.ones(2, 4))
    self.assertEqual((2, 4), tuple(output.shape))  # The input is untouched.
    self.assertEqual({}, hooks.on_step_end(pipe, 0, 999, {}))
    timing = hooks.end()
    self.assertEqual(2000.0, timing.text_encode_ms)
    self.assertEqual((1000.0,), timing.denoise_step_ms)
    self.assertEqual(4000.0, timing.vae_decode_ms)
    hooks.close()
    self.assertEqual(0, len(pipe.transformer._forward_pre_hooks))
    pipe.transformer(torch.ones(2, 4))  # No recorder is touched any more.
    self.assertEqual(8, len(scripted.events))


class _KwargsHookedTransformer:
  """Keeps forward pre-hooks with `with_kwargs=True`, as torch.nn.Module."""

  def __init__(self):
    self.hooks: dict[int, Any] = {}

  def register_forward_pre_hook(self, hook, *, with_kwargs: bool = False):
    assert with_kwargs
    key = len(self.hooks)
    self.hooks[key] = hook
    transformer = self

    class Handle:

      def remove(self):
        del transformer.hooks[key]

    return Handle()

  def __call__(self, *args, **kwargs):
    for hook in list(self.hooks.values()):
      hook(self, args, kwargs)


class _FakeScheduler:

  def __init__(self):
    self.step_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

  def step(self, model_output, timestep, sample, return_dict=False):
    self.step_calls.append(
        ((model_output, timestep, sample), {'return_dict': return_dict})
    )
    return ('stepped', timestep, sample)


class SchedulerStepPhaseHooksTest(unittest.TestCase):

  def test_timing_matches_scripted_clock_and_scheduler_step_passes_through(
      self,
  ):
    # X8
    pipe = types.SimpleNamespace(
        transformer=_KwargsHookedTransformer(),
        scheduler=_FakeScheduler(),
    )
    scripted = _ScriptedClock([10.0, 10.5, 11.0, 11.25, 11.75, 12.0, 12.125])
    hooks = bench_torch.SchedulerStepPhaseHooks(
        pipe, steps=4, sync=scripted.sync, clock=scripted.clock
    )
    hooks.begin()
    returns = []
    for step in range(4):
      pipe.transformer(
          hidden_states=torch.zeros(1, 4, 8),
          encoder_hidden_states=torch.zeros(1, 80, 4),
      )
      returns.append(
          pipe.scheduler.step(
              f'noise-{step}', step, f'lat-{step}', return_dict=False
          )
      )
    timing = hooks.end()
    self.assertEqual(500.0, timing.text_encode_ms)
    self.assertEqual((500.0, 250.0, 500.0, 250.0), timing.denoise_step_ms)
    self.assertEqual(125.0, timing.vae_decode_ms)
    self.assertEqual(['sync', 'clock'] * 7, scripted.events)
    self.assertEqual(
        [('stepped', step, f'lat-{step}') for step in range(4)], returns
    )
    self.assertEqual(
        [
            ((f'noise-{step}', step, f'lat-{step}'), {'return_dict': False})
            for step in range(4)
        ],
        pipe.scheduler.step_calls,
    )
    self.assertEqual(80, hooks.text_tokens)

  def test_close_outside_calls_and_wrong_step_counts(self):
    # X9
    pipe = types.SimpleNamespace(
        transformer=_KwargsHookedTransformer(),
        scheduler=_FakeScheduler(),
    )
    hooks = bench_torch.SchedulerStepPhaseHooks(
        pipe, steps=2, sync=lambda: None
    )
    self.assertIn('step', vars(pipe.scheduler))
    # Outside begin() .. end() passes through without error.
    self.assertEqual(
        ('stepped', 0, 'lat'),
        pipe.scheduler.step('noise', 0, 'lat', return_dict=False),
    )

    # One step too few raises ProtocolError in end().
    hooks.begin()
    pipe.transformer(encoder_hidden_states=torch.zeros(1, 80, 4))
    pipe.scheduler.step('noise', 0, 'lat', return_dict=False)
    with self.assertRaisesRegex(t2i_timing.ProtocolError, '1 step ends'):
      hooks.end()

    # One step too many raises ProtocolError on the extra step.
    hooks.begin()
    pipe.transformer(encoder_hidden_states=torch.zeros(1, 80, 4))
    pipe.scheduler.step('noise', 0, 'lat', return_dict=False)
    pipe.scheduler.step('noise', 1, 'lat', return_dict=False)
    with self.assertRaisesRegex(
        t2i_timing.ProtocolError, 'more than the expected 2'
    ):
      pipe.scheduler.step('noise', 2, 'lat', return_dict=False)

    hooks.close()
    self.assertNotIn('step', vars(pipe.scheduler))
    self.assertEqual({}, pipe.transformer.hooks)

  def test_pre_hook_on_real_torch_module_with_kwargs_fires_and_is_removed(
      self,
  ):
    # X10
    class KwargModule(torch.nn.Module):

      def forward(self, hidden_states, encoder_hidden_states=None):
        del encoder_hidden_states
        return hidden_states

    pipe = types.SimpleNamespace(
        transformer=KwargModule(), scheduler=_FakeScheduler()
    )
    scripted = _ScriptedClock([0.0, 2.0, 3.0, 7.0])
    hooks = bench_torch.SchedulerStepPhaseHooks(
        pipe, steps=1, sync=scripted.sync, clock=scripted.clock
    )
    self.assertEqual(1, len(pipe.transformer._forward_pre_hooks))
    hooks.begin()
    output = pipe.transformer(
        hidden_states=torch.ones(1, 4, 8),
        encoder_hidden_states=torch.zeros(1, 80, 4),
    )
    self.assertEqual((1, 4, 8), tuple(output.shape))
    pipe.scheduler.step(output, 0, output, return_dict=False)
    timing = hooks.end()
    self.assertEqual(80, hooks.text_tokens)
    self.assertEqual(2000.0, timing.text_encode_ms)
    self.assertEqual((1000.0,), timing.denoise_step_ms)
    self.assertEqual(4000.0, timing.vae_decode_ms)
    hooks.close()
    self.assertEqual(0, len(pipe.transformer._forward_pre_hooks))
    self.assertNotIn('step', vars(pipe.scheduler))
    pipe.transformer(
        hidden_states=torch.ones(1, 4, 8),
        encoder_hidden_states=torch.zeros(1, 16, 4),
    )
    self.assertEqual(8, len(scripted.events))


class DefaultMaxSequenceLengthTest(unittest.TestCase):

  def test_default_applies_only_inside_the_context(self):

    class Pipeline:

      def __call__(self, prompt, max_sequence_length=512):
        return prompt, max_sequence_length

    pipe = Pipeline()
    self.assertEqual(('a', 512), pipe('a'))
    with bench_torch.default_max_sequence_length(pipe, 256):
      self.assertEqual(('a', 256), pipe('a'))
      self.assertEqual(('a', 128), pipe('a', max_sequence_length=128))
      self.assertEqual(('b', 256), Pipeline()('b'))
    self.assertEqual(('a', 512), pipe('a'))

  def test_original_call_is_restored_after_an_error(self):

    class Pipeline:

      def __call__(self, max_sequence_length=512):
        raise RuntimeError(f'failed at {max_sequence_length}')

    pipe = Pipeline()
    with self.assertRaisesRegex(RuntimeError, 'failed at 256'):
      with bench_torch.default_max_sequence_length(pipe, 256):
        pipe()
    with self.assertRaisesRegex(RuntimeError, 'failed at 512'):
      pipe()


class TorchBackendTest(BenchTorchTestCase):
  """The real backend class against the stub NVIDIA module, on CPU."""

  def setUp(self):
    super().setUp()
    self.stub = bench_torch.load_nv_module(self.nv_demo_dir)
    self.imported: list[str] = []
    self._pipelines: list[Any] = []

  def import_module(self, name: str) -> Any:
    self.imported.append(name)
    if name == 'torch':
      return torch
    if name == 'diffusers':
      return types.SimpleNamespace(Flux2KleinPipeline=self.stub.StubPipeline)
    if name == 'torch_tensorrt.dynamo.runtime':
      return types.SimpleNamespace(
          TorchTensorRTModule=self.stub.TorchTensorRTModule
      )
    raise ImportError(name)

  def backend_factory(self, args: argparse.Namespace, plan: bench_torch.Plan):
    return bench_torch.TorchBackend(
        plan,
        nv_demo_dir=args.nv_demo_dir,
        cache_dir=args.cache_dir,
        device='cpu',
        import_module=self.import_module,
        nv_module_loader=lambda directory: self.stub,
    )

  def calls(self, name: str) -> list[Any]:
    return [call[1] for call in self.stub.CALLS if call[0] == name]

  def generation_calls(self) -> list[dict[str, Any]]:
    """Pipeline calls that generated images (not the capture run)."""
    pipes = [obj for obj in self._pipelines if obj.calls]
    calls = []
    for pipe in pipes:
      for call in pipe.calls:
        if call.get('output_type') == 'pt':
          calls.append(call)
    return calls

  def run_backend(self, argv):
    self._pipelines = []
    original_init = self.stub.StubPipeline.__init__
    pipelines = self._pipelines

    def recording_init(pipe):
      original_init(pipe)
      pipelines.append(pipe)

    with mock.patch.object(self.stub.StubPipeline, '__init__', recording_init):
      return self.run_main(argv, self.backend_factory)

  def test_eager_wiring(self):
    status, _, stderr = self.run_backend(self.eager_argv())
    self.assertEqual(0, status, stderr)
    result = t2i_result.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertEqual(['torch', 'diffusers'], self.imported)
    self.assertEqual(
        [(self.model_dir, torch.bfloat16)], self.stub.StubPipeline.loaded_from
    )
    (pipe,) = self._pipelines
    self.assertEqual('cpu', pipe.device)
    self.assertEqual({'disable': True}, pipe.progress_bar_config)
    self.assertEqual([], self.calls('init'))
    self.assertEqual(0, result['init']['trt_engine_modules'])
    self.assertIsNone(result['init']['export_ms'])
    self.assertIsNone(result['init']['compile_ms'])
    self.assertIsNone(result['init']['jit_ms'])
    self.assertEqual('bf16', result['config']['settings']['dtype'])
    self.assertEqual('bf16', result['config']['precision']['transformer'])
    self.assertIsNone(result['vram']['torch_max_memory_allocated_mib'])

    calls = self.generation_calls()
    self.assertEqual(12, len(calls))
    prompts = t2i_protocol.load_prompts(t2i_testing.PROMPTS_PATH)
    header = t2i_protocol.read_npy_header(self.latents_path)
    for index, call in enumerate(calls):
      self.assertEqual(prompts[index % 8], call['prompt'])
      self.assertEqual(_SIZE, call['height'])
      self.assertEqual(_SIZE, call['width'])
      self.assertEqual(_STEPS, call['num_inference_steps'])
      self.assertEqual(1.0, call['guidance_scale'])
      self.assertEqual(1, call['num_images_per_prompt'])
      self.assertEqual(256, call['max_sequence_length'])
      self.assertEqual('pt', call['output_type'])
      latents = call['latents']
      self.assertEqual((1, 128, 2, 2), tuple(latents.shape))
      self.assertEqual(torch.float32, latents.dtype)
      self.assertEqual('cpu', latents.device.type)
      expected = t2i_protocol.read_npy_f4_slice(
          self.latents_path, header, index
      )
      self.assertEqual(list(expected), latents.reshape(-1).tolist())
      self.assertNotIn('generator', call)
    # Images are the stub's tensors, converted to 8 bit.
    with Image.open(os.path.join(self.out_dir, 'images', 'img_000.png')) as png:
      self.assertEqual((_SIZE, _SIZE), png.size)
    for image in result['images']:
      self.assertEqual(_STEPS, len(image['denoise_step_ms']))
      self.assertGreaterEqual(image['postprocess_ms'], 0.0)
      self.assertFalse(image['degenerate'])

  def test_trt_demo_wiring_at_256(self):
    status, _, stderr = self.run_backend(
        self.trt_argv(
            'trt_demo', '--engine_cache', 'on', '--runtime_cache', 'off'
        )
    )
    self.assertEqual(0, status, stderr)
    result = t2i_result.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertEqual(
        ['torch', 'diffusers', 'torch_tensorrt.dynamo.runtime'], self.imported
    )
    # The demo object got the cache directory and both cache flags.
    self.assertEqual(
        [{
            'cache_dir': os.path.join(self.cache_dir, 'nv'),
            'device': 'cpu',
            'enable_engine_cache': True,
            'enable_runtime_cache': False,
        }],
        self.calls('init'),
    )
    # load() ran once, and its _download returned the two local paths (D1).
    self.assertEqual(
        [(self.model_dir, self.fp8_checkpoint)], self.calls('load')
    )
    self.assertEqual([], self.stub.StubPipeline.loaded_from)
    self.assertEqual(
        [{
            'batch_size': 1,
            'height': _SIZE,
            'width': _SIZE,
            'weight_streaming_budget': None,
            'pipe_is_set': True,
        }],
        self.calls('compile_transformer'),
    )
    (pipe,) = self._pipelines
    # The capture run of compile_transformer saw the injected text length
    # (D4); the generation calls pass their own.
    capture_call = pipe.calls[0]
    self.assertEqual('latent', capture_call['output_type'])
    self.assertEqual(256, capture_call['max_sequence_length'])
    calls = self.generation_calls()
    self.assertEqual(12, len(calls))
    for call in calls:
      self.assertEqual(256, call['max_sequence_length'])
      self.assertEqual(1.0, call['guidance_scale'])
      self.assertEqual('pt', call['output_type'])
      self.assertEqual((1, 128, 2, 2), tuple(call['latents'].shape))
    # After the run the pipeline class has its own __call__ again.
    self.assertNotIn(
        'max_sequence_length', self._call_kwargs_of_a_fresh_pipeline()
    )

    init = result['init']
    self.assertEqual(1500.0, init['load_ms'])
    self.assertEqual(2000.0, init['export_ms'])
    self.assertEqual(30000.0, init['compile_ms'])
    self.assertEqual(4000.0, init['jit_ms'])
    self.assertEqual(1, init['trt_engine_modules'])
    settings = result['config']['settings']
    self.assertEqual(
        {'TorchTensorRTModule': 1}, settings['trt_engine_module_classes']
    )
    self.assertIs(settings['immutable_weights'], False)
    self.assertEqual(
        {
            'immutable_weights': False,
            'enable_weight_streaming': False,
            'engine_cache_dir': os.path.join(
                self.cache_dir, 'nv', 'torchtrt_engines'
            ),
        },
        settings['torchtrt_compile_options'],
    )
    self.assertIs(settings['engine_cache'], True)
    self.assertIs(settings['runtime_cache'], False)
    self.assertEqual('fp8+bf16', result['config']['precision']['transformer'])
    self.assertEqual('cold', result['cache']['state'])

  def _call_kwargs_of_a_fresh_pipeline(self) -> dict[str, Any]:
    pipe = self.stub.StubPipeline()
    pipe(height=16, width=16, num_inference_steps=1)
    return pipe.calls[0]

  def test_trt_demo_at_512_injects_nothing(self):
    self.latents_path = t2i_testing.write_latents(
        self.latents_dir, _SIZE, _SIZE, 16
    )
    argv = self.trt_argv('trt_demo', '--weight_streaming_budget', '0.5')
    argv[argv.index('--max_sequence_length') + 1] = '512'
    status, _, stderr = self.run_backend(argv)
    self.assertEqual(0, status, stderr)
    (pipe,) = self._pipelines
    self.assertNotIn('max_sequence_length', pipe.calls[0])
    for call in self.generation_calls():
      self.assertEqual(512, call['max_sequence_length'])
    self.assertEqual(
        0.5, self.calls('compile_transformer')[0]['weight_streaming_budget']
    )
    result = self.result()
    self.assertIs(
        result['config']['settings']['torchtrt_compile_options'][
            'enable_weight_streaming'
        ],
        True,
    )
    self.assertIs(result['config']['settings']['immutable_weights'], True)

  def test_trt_fp16_wiring(self):
    status, _, stderr = self.run_backend(self.trt_argv('trt_fp16'))
    self.assertEqual(0, status, stderr)
    result = t2i_result.load_result(os.path.join(self.out_dir, 'result.json'))
    # No load() and so no FP8 checkpoint: the pipeline comes from the common
    # loader and is set before compiling.
    self.assertEqual([], self.calls('load'))
    self.assertEqual(
        [(self.model_dir, torch.bfloat16)], self.stub.StubPipeline.loaded_from
    )
    self.assertEqual(
        [name for name, *_ in self.stub.CALLS],
        [
            'init',
            'from_pretrained',
            'compile_transformer',
            'configure_runtime_cache',
            'cleanup',
        ],
    )
    self.assertTrue(self.calls('compile_transformer')[0]['pipe_is_set'])
    self.assertEqual(
        {
            'cache_dir': os.path.join(self.cache_dir, 'nv'),
            'device': 'cpu',
            'enable_engine_cache': False,
            'enable_runtime_cache': True,
        },
        self.calls('init')[0],
    )
    self.assertEqual('bf16', result['config']['precision']['transformer'])
    self.assertEqual(
        'torch-tensorrt-rtx', result['config']['accelerator']['transformer']
    )
    self.assertIsNone(result['inputs']['model']['fp8_checkpoint'])
    self.assertEqual(1, result['init']['trt_engine_modules'])
    self.assertEqual(12, len(self.generation_calls()))

  def test_transformer_without_an_engine_module_fails_init(self):
    self.stub.ENGINE_MODULES = 0
    status, stdout, _ = self.run_backend(self.trt_argv('trt_fp16'))
    self.assertEqual(4, status)
    self.assertIn('status=failed exit=4', stdout)
    result = self.result()
    self.assertEqual([], t2i_result.validate(result))
    self.assertEqual('init', result['error']['phase'])
    self.assertIn(
        'the transformer was not compiled: no TensorRT engine module',
        result['error']['message'],
    )
    self.assertEqual([], result['images'])
    self.assertEqual([], self.generation_calls())

  def test_transformer_that_was_not_replaced_fails_init(self):
    self.stub.WRAP_COMPILED = False
    status, _, _ = self.run_backend(self.trt_argv('trt_demo'))
    self.assertEqual(4, status)
    result = self.result()
    self.assertEqual('init', result['error']['phase'])
    self.assertIn(
        'the transformer was not compiled: the pipeline would call a'
        ' StubTransformer, not CompiledFlux2Transformer',
        result['error']['message'],
    )

  def test_engine_module_under_two_class_names_is_counted_once(self):
    base_class = self.stub.TorchTensorRTModule
    sub_class = type('SubTrt', (base_class,), {})
    self.stub.ENGINE_CLASS = sub_class
    original_import_module = self.import_module

    def import_module(name: str) -> Any:
      if name == 'torch_tensorrt.dynamo.runtime':
        return types.SimpleNamespace(
            TorchTensorRTModule=base_class,
            PythonTorchTensorRTModule=sub_class,
        )
      return original_import_module(name)

    with mock.patch.object(self, 'import_module', import_module):
      status, _, stderr = self.run_backend(self.trt_argv('trt_fp16'))
    self.assertEqual(0, status, stderr)
    result = self.result()
    self.assertEqual(1, result['init']['trt_engine_modules'])
    self.assertEqual(
        {'TorchTensorRTModule': 1, 'PythonTorchTensorRTModule': 1},
        result['config']['settings']['trt_engine_module_classes'],
    )

  def test_alias_of_the_engine_class_is_counted_once(self):
    self.stub.ENGINE_MODULES = 2
    base_class = self.stub.TorchTensorRTModule
    original_import_module = self.import_module

    def import_module(name: str) -> Any:
      if name == 'torch_tensorrt.dynamo.runtime':
        return types.SimpleNamespace(
            TorchTensorRTModule=base_class,
            PythonTorchTensorRTModule=base_class,
        )
      return original_import_module(name)

    with mock.patch.object(self, 'import_module', import_module):
      status, _, stderr = self.run_backend(self.trt_argv('trt_fp16'))
    self.assertEqual(0, status, stderr)
    self.assertEqual(2, self.result()['init']['trt_engine_modules'])

  def test_runtime_cache_is_saved_before_the_cache_is_listed(self):
    runtime_cache = os.path.join('nv', 'runtime.cache')
    cold_dir = os.path.join(self.tmp, 'runs', 'cold')
    argv = self.trt_argv('trt_fp16')
    argv[argv.index('--out_dir') + 1] = cold_dir
    # Nothing but bench_torch holds the pipeline here, as on the device.
    status, _, stderr = self.run_main(argv, self.backend_factory)
    self.assertEqual(0, status, stderr)
    cold = t2i_result.load_result(os.path.join(cold_dir, 'result.json'))
    self.assertEqual([None], self.calls('cleanup'))
    self.assertIn(
        {'path': runtime_cache, 'bytes': len('jit kernels')},
        cold['cache']['files_after'],
    )
    self.assertNotIn('RUNTIME_CACHE_NOT_SAVED', cold['warnings'])

    warm_dir = os.path.join(self.tmp, 'runs', 'warm')
    argv = self.trt_argv('trt_fp16', '--cache_state', 'warm')
    argv[argv.index('--out_dir') + 1] = warm_dir
    status, _, stderr = self.run_main(argv, self.backend_factory)
    self.assertEqual(0, status, stderr)
    warm = t2i_result.load_result(os.path.join(warm_dir, 'result.json'))
    self.assertIn(
        {'path': runtime_cache, 'bytes': len('jit kernels')},
        warm['cache']['files_before'],
    )

  def test_runtime_cache_is_detached_before_the_pipeline_is_dropped(self):
    # B15: NVIDIA's own call, on the compiled transformer, with None.
    status, _, stderr = self.run_backend(self.trt_argv('trt_demo'))
    self.assertEqual(0, status, stderr)
    self.assertEqual(
        [{'path': None, 'compiled': 'CompiledFlux2Transformer'}],
        self.calls('configure_runtime_cache'),
    )
    names = [name for name, *_ in self.stub.CALLS]
    self.assertLess(
        names.index('configure_runtime_cache'), names.index('cleanup')
    )
    self.assertGreater(
        names.index('configure_runtime_cache'),
        names.index('compile_transformer'),
    )

  def test_engine_kept_alive_still_saves_its_runtime_cache(self):
    # What the device showed: something keeps the engine alive until the
    # interpreter exits, so releasing the pipeline writes nothing. Only the
    # detach call does.
    self.stub.KEEP_ENGINES_ALIVE = True
    status, _, stderr = self.run_main(
        self.trt_argv('trt_fp16'), self.backend_factory
    )
    self.assertEqual(0, status, stderr)
    result = t2i_result.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertEqual(1, len(self.stub.KEEPER.engines))  # Still alive.
    self.assertIn(
        {
            'path': os.path.join('nv', 'runtime.cache'),
            'bytes': len('jit kernels'),
        },
        result['cache']['files_after'],
    )
    self.assertNotIn('RUNTIME_CACHE_NOT_SAVED', result['warnings'])
    with open(os.path.join(self.out_dir, 'run.log'), encoding='utf-8') as f:
      self.assertNotIn('still alive', f.read())

  def test_missing_runtime_cache_names_what_holds_the_engine(self):
    self.stub.KEEP_ENGINES_ALIVE = True
    self.stub.SAVE_RUNTIME_CACHE = False
    status, _, stderr = self.run_main(
        self.trt_argv('trt_fp16'), self.backend_factory
    )
    self.assertEqual(0, status, stderr)
    result = t2i_result.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertIn('RUNTIME_CACHE_NOT_SAVED', result['warnings'])
    with open(os.path.join(self.out_dir, 'run.log'), encoding='utf-8') as f:
      log = f.read()
    (line,) = [line for line in log.splitlines() if 'still alive' in line]
    self.assertIn(' WARNING ', line)
    self.assertIn(os.path.join(self.cache_dir, 'nv', 'runtime.cache'), line)
    self.assertIn('engine module 1 of 1 (TorchTensorRTModule)', line)
    # The engine sits in a list that is an attribute of the keeper.
    self.assertRegex(line, r'list of \[(dict of \[)?[\w.]*_EngineKeeper\]?\]')
    self.assertNotIn('frame of describe_referrers', line)

  def test_missing_runtime_cache_with_no_engine_left_says_so(self):
    self.stub.SAVE_RUNTIME_CACHE = False
    status, _, stderr = self.run_main(
        self.trt_argv('trt_fp16'), self.backend_factory
    )
    self.assertEqual(0, status, stderr)
    with open(os.path.join(self.out_dir, 'run.log'), encoding='utf-8') as f:
      log = f.read()
    self.assertIn('no engine module is alive any more', log)
    self.assertNotIn('still alive', log)

  def test_detach_that_writes_nothing_leaves_the_cache_to_the_release(self):
    # A torch-tensorrt that does not save on detach: the cache is attached
    # again, and releasing the engine writes it as it did before.
    self.stub.SAVE_ON_DETACH = False
    status, _, stderr = self.run_main(
        self.trt_argv('trt_fp16'), self.backend_factory
    )
    self.assertEqual(0, status, stderr)
    runtime_cache = os.path.join(self.cache_dir, 'nv', 'runtime.cache')
    self.assertEqual(
        [None, pathlib.Path(runtime_cache)],
        [call['path'] for call in self.calls('configure_runtime_cache')],
    )
    result = t2i_result.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertIn(
        {
            'path': os.path.join('nv', 'runtime.cache'),
            'bytes': len('jit kernels'),
        },
        result['cache']['files_after'],
    )
    self.assertNotIn('RUNTIME_CACHE_NOT_SAVED', result['warnings'])
    with open(os.path.join(self.out_dir, 'run.log'), encoding='utf-8') as f:
      self.assertIn('attaching it again', f.read())

  def test_detach_that_raises_does_not_stop_the_teardown(self):
    self.stub.FAIL_DETACH = True
    status, _, stderr = self.run_main(
        self.trt_argv('trt_fp16'), self.backend_factory
    )
    self.assertEqual(0, status, stderr)
    result = t2i_result.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertEqual([None], self.calls('cleanup'))
    # Releasing the engine wrote the cache, as before.
    self.assertNotIn('RUNTIME_CACHE_NOT_SAVED', result['warnings'])
    self.assertNotIn('FINALIZE_STEP_FAILED:close', result['warnings'])
    with open(os.path.join(self.out_dir, 'run.log'), encoding='utf-8') as f:
      self.assertIn('cannot detach the runtime cache', f.read())

  def test_runtime_cache_off_or_eager_detaches_nothing(self):
    status, _, stderr = self.run_main(
        self.trt_argv('trt_fp16', '--runtime_cache', 'off'),
        self.backend_factory,
    )
    self.assertEqual(0, status, stderr)
    self.assertEqual([], self.calls('configure_runtime_cache'))
    self.out_dir = os.path.join(self.tmp, 'runs', 'eager')
    argv = self.eager_argv()
    argv[argv.index('--out_dir') + 1] = self.out_dir
    status, _, stderr = self.run_main(argv, self.backend_factory)
    self.assertEqual(0, status, stderr)
    self.assertEqual([], self.calls('configure_runtime_cache'))

  def test_describe_referrers(self):
    class Holder:

      def __init__(self, held):
        self.held = held

    target = torch.nn.Identity()
    # Whether the frame of this test shows up depends on the interpreter.
    self.assertEqual(
        [], _without_frames(bench_torch.describe_referrers(target))
    )
    in_list = [target]
    holder = Holder(target)
    # An attribute is held by the object or by its `__dict__`, depending on
    # the interpreter; either way the class is named.
    names = _without_frames(
        bench_torch.describe_referrers(target, skip=[in_list])
    )
    self.assertEqual(1, len(names), names)
    self.assertRegex(names[0], r'^(dict of \[)?[\w.<>]*Holder\]?$')
    outer = Holder(in_list)
    names = _without_frames(bench_torch.describe_referrers(target))
    self.assertEqual(2, len(names), names)
    self.assertRegex(names[1], r'^list of \[(dict of \[)?[\w.<>]*Holder\]?\]$')
    self.assertEqual(
        'list',
        _without_frames(bench_torch.describe_referrers(target, depth=0))[-1],
    )
    del holder, outer

  def test_cold_run_that_saves_no_runtime_cache_and_the_refused_warm_run(self):
    self.stub.SAVE_RUNTIME_CACHE = False
    cold_dir = os.path.join(self.tmp, 'runs', 'cold')
    argv = self.trt_argv('trt_fp16')
    argv[argv.index('--out_dir') + 1] = cold_dir
    status, _, stderr = self.run_main(argv, self.backend_factory)
    self.assertEqual(0, status, stderr)
    cold = t2i_result.load_result(os.path.join(cold_dir, 'result.json'))
    self.assertIn('RUNTIME_CACHE_NOT_SAVED', cold['warnings'])
    self.assertNotIn(
        os.path.join('nv', 'runtime.cache'),
        [entry['path'] for entry in cold['cache']['files_after']],
    )
    # Something else is in the cache, so only the runtime cache is missing.
    self._touch(os.path.join(self.cache_dir, 'cuda_compute_cache', 'x'), 'x')

    argv = self.trt_argv('trt_fp16', '--cache_state', 'warm')
    status, stdout, _ = self.run_main(argv, self.backend_factory)
    self.assertEqual(3, status)
    self.assertIn('status=failed exit=3', stdout)
    result = self.result()
    self.assertEqual([], t2i_result.validate(result))
    self.assertEqual('preflight', result['error']['phase'])
    self.assertIn(
        os.path.join(self.cache_dir, 'nv', 'runtime.cache')
        + ': missing or empty',
        result['error']['message'],
    )
    self.assertEqual(1, len(self.calls('compile_transformer')))  # Cold only.

  def test_runtime_cache_off_needs_no_runtime_cache_file(self):
    self.stub.SAVE_RUNTIME_CACHE = False
    status, _, stderr = self.run_main(
        self.trt_argv('trt_fp16', '--runtime_cache', 'off'),
        self.backend_factory,
    )
    self.assertEqual(0, status, stderr)
    self.assertNotIn('RUNTIME_CACHE_NOT_SAVED', self.result()['warnings'])

  def test_empty_runtime_cache_file_does_not_count(self):
    self.stub.SAVE_RUNTIME_CACHE = False
    argv = self.trt_argv('trt_fp16')
    argv[argv.index('--out_dir') + 1] = os.path.join(self.tmp, 'runs', 'cold')
    self.assertEqual(0, self.run_main(argv, self.backend_factory)[0])
    self._touch(os.path.join(self.cache_dir, 'nv', 'runtime.cache'), '')
    self._touch(os.path.join(self.cache_dir, 'other'), 'x')
    status, _, _ = self.run_main(
        self.trt_argv('trt_fp16', '--cache_state', 'warm'), self.backend_factory
    )
    self.assertEqual(3, status)
    self.assertIn('missing or empty', self.result()['error']['message'])

  def _backend_on(
      self, device: str, fake_torch: Any
  ) -> bench_torch.TorchBackend:
    args = bench_torch.parse_args(self.eager_argv())
    backend = bench_torch.TorchBackend(
        bench_torch.build_plan(args),
        nv_demo_dir=None,
        cache_dir=None,
        device=device,
        import_module=lambda name: fake_torch
        if name == 'torch'
        else (types.SimpleNamespace(Flux2KleinPipeline=self.stub.StubPipeline)),
    )
    backend.init()
    return backend

  def test_memory_stats_on_cuda(self):
    cuda = types.SimpleNamespace(
        is_available=lambda: True,
        max_memory_allocated=lambda: 3 << 30,
        max_memory_reserved=lambda: 4 << 30,
        synchronize=lambda: None,
    )
    fake_torch = types.SimpleNamespace(bfloat16=torch.bfloat16, cuda=cuda)
    self.assertEqual(
        {
            'torch_max_memory_allocated_mib': 3072.0,
            'torch_max_memory_reserved_mib': 4096.0,
        },
        self._backend_on('cuda', fake_torch).memory_stats(),
    )

  def test_memory_stats_when_cuda_is_unavailable_or_broken(self):
    nones = {
        'torch_max_memory_allocated_mib': None,
        'torch_max_memory_reserved_mib': None,
    }

    def broken():
      raise RuntimeError('CUDA error: insufficient driver')

    unavailable = types.SimpleNamespace(
        is_available=lambda: False, max_memory_allocated=broken
    )
    fake_torch = types.SimpleNamespace(
        bfloat16=torch.bfloat16, cuda=unavailable
    )
    self.assertEqual(nones, self._backend_on('cuda', fake_torch).memory_stats())

    raising = types.SimpleNamespace(
        is_available=lambda: True,
        max_memory_allocated=broken,
        max_memory_reserved=broken,
    )
    fake_torch = types.SimpleNamespace(bfloat16=torch.bfloat16, cuda=raising)
    backend = self._backend_on('cuda', fake_torch)
    with self.assertLogs(level='ERROR') as logs:
      self.assertEqual(nones, backend.memory_stats())
    self.assertIn('cannot read the CUDA allocator', '\n'.join(logs.output))
    # Before init there is nothing to ask.
    args = bench_torch.parse_args(self.eager_argv())
    fresh = bench_torch.TorchBackend(
        bench_torch.build_plan(args), nv_demo_dir=None, cache_dir=None
    )
    self.assertEqual(nones, fresh.memory_stats())

  def test_close_releases_the_pipeline_and_is_repeatable(self):
    backend = self._backend_on('cpu', torch)
    pipeline = weakref.ref(backend._pipe)  # pylint: disable=protected-access
    self.assertIsNotNone(pipeline())
    backend.close()
    self.assertIsNone(pipeline())
    backend.close()
    with self.assertRaisesRegex(RuntimeError, r'generate\(\) before init'):
      backend.generate(
          t2i_protocol.build_schedule(0, 1)[0], 'prompt', array.array('f')
      )

  def test_engine_modules_of_either_runtime_class_are_counted(self):
    self.stub.ENGINE_MODULES = 3
    python_runtime_class = self.stub.TorchTensorRTModule
    original_import_module = self.import_module

    def import_module(name: str) -> Any:
      if name == 'torch_tensorrt.dynamo.runtime':
        # A build whose engine modules are of the Python runtime class.
        return types.SimpleNamespace(
            TorchTensorRTModule=type('Unused', (torch.nn.Module,), {}),
            PythonTorchTensorRTModule=python_runtime_class,
        )
      return original_import_module(name)

    with mock.patch.object(self, 'import_module', import_module):
      status, _, stderr = self.run_backend(self.trt_argv('trt_fp16'))
    self.assertEqual(0, status, stderr)
    result = self.result()
    self.assertEqual(3, result['init']['trt_engine_modules'])
    self.assertEqual(
        {'TorchTensorRTModule': 0, 'PythonTorchTensorRTModule': 3},
        result['config']['settings']['trt_engine_module_classes'],
    )


class _Flux3StubEnv:
  """Stubs diffusers' FLUX.3 modular pipeline with real CPU torch tensors.

  Follows the four contracts of 05_flux3_spec.md section 4 (a) to (d):
  (a) passes `img_ids` and `txt_ids` only if `transformer.forward`'s signature
      names them, with non-contiguous `hidden_states` and expanded `timestep`;
  (b) calls `self.scheduler.step(noise, t, latents, return_dict=False)` once
      per step, looked up on the instance each time;
  (c) with `output='images'` returns a `(1, 3, H, W)` tensor in `[0, 1]`;
  (d) `load_components` records its arguments and sets only named components.
  """

  def __init__(
      self,
      *,
      skip_components: set[str] | None = None,
      text_tokens_by_call: Mapping[int, int] | None = None,
      fp8_linear_count: int = 3,
      text_encoder_dtype: Any = None,
      vae_dtype: Any = None,
      scheduler_shift: float = 6.93,
      scheduler_sigmas: Sequence[float] | None = None,
      extra_transformer_inputs: Mapping[str, Any] | None = None,
      record_runtime_events: bool = False,
  ):
    self.events: list[tuple[str, Any]] = []
    self.skip_components = set(skip_components or ())
    self.text_tokens_by_call = dict(text_tokens_by_call or {})
    self.fp8_linear_count = fp8_linear_count
    self.text_encoder_dtype = text_encoder_dtype
    self.vae_dtype = vae_dtype
    self.scheduler_shift = scheduler_shift
    self.scheduler_sigmas = list(
        scheduler_sigmas
        if scheduler_sigmas is not None
        else [round(1.0 - i / 16.0, 6) for i in range(17)]
    )
    self.extra_transformer_inputs = dict(extra_transformer_inputs or {})
    self.record_runtime_events = record_runtime_events
    self.pipes: list[Any] = []
    self.from_single_file_calls: list[dict[str, Any]] = []
    self.fp8_transformers: list[Any] = []
    self.diffusers = self._build_diffusers()

  def _build_diffusers(self) -> Any:
    env = self

    class BFLQuantizationConfig:
      pass

    class BFLFP8RLinear(torch.nn.Module):

      def forward(self, x):
        return x

    class StubComponent(torch.nn.Module):

      def __init__(self, name, dtype):
        super().__init__()
        self._name = name
        self._dtype = dtype
        self.device = None

      @property
      def dtype(self):
        return self._dtype

      def to(self, *args: Any, **kwargs: Any) -> Any:
        device = args[0] if args else kwargs.get('device')
        self.device = device
        env.events.append((f'{self._name}.to', device))
        return self

    class StubFlux3Transformer(torch.nn.Module):

      def __init__(self, dtype, fp8_layers=0):
        super().__init__()
        self._dtype = dtype
        self.config = {'stub': True}
        self.device = None
        self.fp8_layers = torch.nn.ModuleList(
            [BFLFP8RLinear() for _ in range(fp8_layers)]
        )

      @property
      def dtype(self):
        return self._dtype

      def to(self, *args: Any, **kwargs: Any) -> Any:
        self.device = args[0] if args else kwargs.get('device')
        return self

      def forward(
          self,
          hidden_states,
          encoder_hidden_states,
          timestep,
          img_ids,
          txt_ids,
          target_timestep=None,
          return_dict=False,
          **extra,
      ):
        del encoder_hidden_states, timestep, img_ids, txt_ids, target_timestep
        del return_dict, extra
        return (hidden_states + 0,)

    class StubScheduler:

      def __init__(self):
        self.config = types.SimpleNamespace(shift=env.scheduler_shift)
        self.sigmas = torch.tensor(env.scheduler_sigmas, dtype=torch.float32)

      def step(self, model_output, timestep, sample, return_dict=False):
        del model_output, timestep, return_dict
        return (sample,)

    class ImageProcessor:

      def pt_to_numpy(self, images):
        return images.cpu().permute(0, 2, 3, 1).float().numpy()

    class StubModularPipeline:

      def __init__(self, model_dir):
        self.model_dir = model_dir
        self.text_encoder: Any = None
        self.tokenizer: Any = None
        self.transformer: Any = None
        self.vae: Any = None
        self.scheduler = StubScheduler()
        self.image_processor = ImageProcessor()
        self.calls: list[dict[str, Any]] = []
        self.transformer_call_keys: list[set[str]] = []
        self.device = None
        self.progress_bar_config = None
        env.pipes.append(self)

      def load_components(self, names=None, dtype=None):
        env.events.append(('load_components', {'names': names, 'dtype': dtype}))
        targets = (
            list(bench_torch.FLUX3_LOADED_COMPONENTS)
            if names is None
            else list(names)
        )
        for name in targets:
          if name in env.skip_components:
            continue
          if name == 'text_encoder':
            self.text_encoder = StubComponent(
                'text_encoder', env.text_encoder_dtype or dtype
            )
          elif name == 'vae':
            self.vae = StubComponent('vae', env.vae_dtype or dtype)
          elif name == 'transformer':
            self.transformer = StubFlux3Transformer(dtype)
          elif name == 'tokenizer':
            self.tokenizer = object()

      def to(self, device):
        self.device = device
        env.events.append(('pipe.to', device))
        for component in (self.text_encoder, self.vae, self.transformer):
          if component is not None and hasattr(component, 'device'):
            component.device = device
        return self

      def set_progress_bar_config(self, **kwargs):
        self.progress_bar_config = kwargs
        env.events.append(('set_progress_bar_config', kwargs))

      def __call__(self, **kwargs):
        call_index = len(self.calls)
        self.calls.append(dict(kwargs))
        if env.record_runtime_events:
          env.events.append((
              'pipe_call',
              {
                  'index': call_index,
                  'steps': kwargs['num_inference_steps'],
                  'prompt': kwargs.get('prompt'),
                  'has_latents': 'latents' in kwargs,
                  'text_encoder_device': (
                      self.text_encoder.device if self.text_encoder else None
                  ),
                  'vae_device': self.vae.device if self.vae else None,
                  'transformer_class': type(self.transformer).__name__,
              },
          ))
        height = kwargs['height']
        width = kwargs['width']
        steps = kwargs['num_inference_steps']
        grid_h, grid_w = height // 16, width // 16
        n_tokens = grid_h * grid_w
        text_len = env.text_tokens_by_call.get(call_index, 80)
        latents = kwargs.get('latents')
        if latents is None:
          latents = torch.zeros((1, 128, grid_h, grid_w), dtype=torch.float32)
        params = inspect.signature(self.transformer.forward).parameters
        for _ in range(steps):
          hidden_states = torch.zeros(
              (1, 128, n_tokens), dtype=torch.bfloat16
          ).transpose(1, 2)
          assert not hidden_states.is_contiguous()
          t_kwargs = {
              'hidden_states': hidden_states,
              'encoder_hidden_states': torch.zeros(
                  (1, text_len, 8), dtype=torch.bfloat16
              ),
              'timestep': torch.tensor(0.5, dtype=torch.bfloat16).expand(1),
              'target_timestep': torch.tensor([0.25], dtype=torch.bfloat16),
              'return_dict': False,
          }
          if 'img_ids' in params:
            t_kwargs['img_ids'] = torch.zeros(
                (n_tokens, 4), dtype=torch.float32
            )
          if 'txt_ids' in params:
            t_kwargs['txt_ids'] = torch.zeros(
                (text_len, 4), dtype=torch.float32
            )
          t_kwargs.update(env.extra_transformer_inputs)
          self.transformer_call_keys.append(set(t_kwargs))
          noise = self.transformer(**t_kwargs)[0]
          self.scheduler.step(
              noise, t_kwargs['timestep'], latents, return_dict=False
          )
        generator = torch.Generator().manual_seed(call_index + 1)
        images = torch.rand((1, 3, height, width), generator=generator)
        if kwargs.get('output') == 'images':
          return images
        return types.SimpleNamespace(images=images)

    class RecordingSubBlocks(dict):

      def pop(self, key, *args):
        env.events.append(('sub_blocks.pop', key))
        return super().pop(key, *args)

    class Flux3DistilledAutoBlocks:

      def __init__(self):
        env.events.append(('Flux3DistilledAutoBlocks', None))
        self.sub_blocks = RecordingSubBlocks(
            {'prompt_upsampler': object(), 'denoise': object()}
        )

      def init_pipeline(self, model_dir):
        env.events.append(('init_pipeline', model_dir))
        return StubModularPipeline(model_dir)

    class Flux3Transformer2DModel:

      @classmethod
      def from_single_file(cls, path, **kwargs):
        env.from_single_file_calls.append({'path': path, **kwargs})
        env.events.append(('from_single_file', path))
        transformer = StubFlux3Transformer(
            kwargs.get('torch_dtype', torch.bfloat16),
            fp8_layers=env.fp8_linear_count,
        )
        env.fp8_transformers.append(transformer)
        return transformer

    return types.SimpleNamespace(
        Flux3DistilledAutoBlocks=Flux3DistilledAutoBlocks,
        Flux3Transformer2DModel=Flux3Transformer2DModel,
        BFLQuantizationConfig=BFLQuantizationConfig,
        BFLFP8RLinear=BFLFP8RLinear,
    )


class Flux3TorchBackendTest(BenchTorchTestCase):
  """Real TorchBackend against the FLUX.3 modular pipeline stub on CPU."""

  def run_flux3(
      self,
      argv: list[str],
      stub_env: _Flux3StubEnv,
      device: str = 'cpu',
  ) -> tuple[int, str, str]:
    def import_module(name: str) -> Any:
      if name == 'torch':
        return torch
      if name == 'diffusers':
        return stub_env.diffusers
      raise ImportError(name)

    def factory(args: argparse.Namespace, plan: bench_torch.Plan):
      return bench_torch.TorchBackend(
          plan,
          nv_demo_dir=args.nv_demo_dir,
          cache_dir=args.cache_dir,
          device=device,
          import_module=import_module,
      )

    return self.run_main(argv, factory)

  def test_flux3_eager_wiring(self):
    # X11
    sigmas = [round(1.0 - i / 16.0, 6) for i in range(17)]
    stub_env = _Flux3StubEnv(
        text_encoder_dtype=torch.float16,
        vae_dtype=torch.float32,
        scheduler_shift=6.93,
        scheduler_sigmas=sigmas,
    )
    status, _, stderr = self.run_flux3(self.flux3_argv('eager'), stub_env)
    self.assertEqual(0, status, stderr)
    self.assertEqual(
        [
            ('Flux3DistilledAutoBlocks', None),
            ('sub_blocks.pop', 'prompt_upsampler'),
            ('init_pipeline', self.flux3_model_dir),
            ('load_components', {'names': None, 'dtype': torch.bfloat16}),
            ('pipe.to', 'cpu'),
            ('set_progress_bar_config', {'disable': True}),
        ],
        stub_env.events,
    )
    self.assertEqual(1, len(stub_env.pipes))
    pipe = stub_env.pipes[0]
    self.assertEqual(12, len(pipe.calls))
    expected_keys = {
        'prompt',
        'height',
        'width',
        'num_inference_steps',
        'latents',
        'output_type',
        'output',
    }
    prompts = t2i_protocol.load_prompts(t2i_testing.PROMPTS_PATH)
    header = t2i_protocol.read_npy_header(self.latents_path)
    for index, call in enumerate(pipe.calls):
      self.assertEqual(expected_keys, set(call))
      self.assertEqual(prompts[index % 8], call['prompt'])
      self.assertEqual(_SIZE, call['height'])
      self.assertEqual(_SIZE, call['width'])
      self.assertEqual(16, call['num_inference_steps'])
      self.assertEqual('pt', call['output_type'])
      self.assertEqual('images', call['output'])
      latents = call['latents']
      self.assertEqual((1, 128, 2, 2), tuple(latents.shape))
      self.assertEqual(torch.float32, latents.dtype)
      expected = t2i_protocol.read_npy_f4_slice(
          self.latents_path, header, index
      )
      self.assertEqual(list(expected), latents.reshape(-1).tolist())

    result = t2i_result.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertTrue(result['summary']['formal'])
    self.assertEqual(6.93, result['config']['settings']['scheduler_shift'])
    self.assertEqual(sigmas, result['config']['settings']['sigmas'])
    self.assertEqual('fp16', result['config']['precision']['text_encoder'])
    self.assertEqual('fp32', result['config']['precision']['vae'])
    self.assertEqual('bf16', result['config']['precision']['transformer'])
    self.assertEqual(0, result['init']['trt_engine_modules'])
    self.assertIsNone(result['init']['export_ms'])
    self.assertIsNone(result['init']['compile_ms'])
    self.assertIsNone(result['init']['jit_ms'])
    self.assertNotIn('step', vars(pipe.scheduler))

  def test_flux3_missing_component_fails_init(self):
    # X12
    stub_env = _Flux3StubEnv(skip_components={'tokenizer'})
    status, _, _ = self.run_flux3(self.flux3_argv('eager'), stub_env)
    self.assertEqual(4, status)
    result = self.result()
    self.assertEqual([], t2i_result.validate(result))
    self.assertEqual('init', result['error']['phase'])
    self.assertIn('tokenizer', result['error']['message'])
    self.assertIn('torchvision', result['error']['message'])

  def test_flux3_wrong_text_window_fails_generate(self):
    # X13
    stub_env = _Flux3StubEnv(text_tokens_by_call={3: 160})
    status, _, _ = self.run_flux3(self.flux3_argv('eager'), stub_env)
    self.assertEqual(5, status)
    result = self.result()
    self.assertEqual([], t2i_result.validate(result))
    self.assertEqual('generate', result['error']['phase'])
    self.assertEqual([0, 1, 2], [img['index'] for img in result['images']])
    self.assertIn('160', result['error']['message'])
    self.assertIn('80', result['error']['message'])

  def test_flux3_eager_fp8_wiring_and_missing_fp8_layers(self):
    # X14
    stub_env = _Flux3StubEnv(fp8_linear_count=3)
    status, _, stderr = self.run_flux3(self.flux3_argv('eager_fp8'), stub_env)
    self.assertEqual(0, status, stderr)
    self.assertIn(
        (
            'load_components',
            {
                'names': ['text_encoder', 'tokenizer', 'vae'],
                'dtype': torch.bfloat16,
            },
        ),
        stub_env.events,
    )
    self.assertEqual(1, len(stub_env.from_single_file_calls))
    call = stub_env.from_single_file_calls[0]
    self.assertEqual(self.flux3_fp8_checkpoint, call['path'])
    self.assertEqual(
        os.path.join(self.flux3_model_dir, 'transformer'), call['config']
    )
    self.assertIsInstance(
        call['quantization_config'], stub_env.diffusers.BFLQuantizationConfig
    )
    self.assertEqual(torch.bfloat16, call['torch_dtype'])
    self.assertEqual('cpu', call['device'])
    self.assertIs(call['local_files_only'], True)
    self.assertEqual(1, len(stub_env.pipes))
    pipe = stub_env.pipes[0]
    self.assertIs(stub_env.fp8_transformers[0], pipe.transformer)

    result = t2i_result.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertEqual('fp8r+bf16', result['config']['precision']['transformer'])
    self.assertEqual(3, result['config']['settings']['fp8_linear_layers'])
    self.assertEqual(
        bench_torch.FP8_KERNEL_DEQUANTIZED,
        result['config']['settings']['fp8_kernel'],
    )
    self.assertEqual(0, result['init']['trt_engine_modules'])

    # A transformer without any BFLFP8RLinear module fails init with exit 4.
    no_fp8_dir = os.path.join(self.tmp, 'runs', 'no_fp8')
    argv = self.flux3_argv('eager_fp8')
    argv[argv.index('--out_dir') + 1] = no_fp8_dir
    empty_env = _Flux3StubEnv(fp8_linear_count=0)
    status, _, _ = self.run_flux3(argv, empty_env)
    self.assertEqual(4, status)
    failed = self.result(no_fp8_dir)
    self.assertEqual([], t2i_result.validate(failed))
    self.assertEqual('init', failed['error']['phase'])
    self.assertIn('without any FP8 linear layer', failed['error']['message'])

  def test_make_flux3_adapter(self):
    # X15
    received: list[dict[str, Any]] = []

    class RecordingCompiled(torch.nn.Module):

      def __init__(self, return_tuple: bool = False):
        super().__init__()
        self._return_tuple = return_tuple

      def forward(self, **kwargs):
        received.append(kwargs)
        for name, value in kwargs.items():
          assert value.is_contiguous(), f'{name} was not contiguous'
        out = kwargs['hidden_states'] + 1
        return (out,) if self._return_tuple else out

    for return_tuple in (False, True):
      with self.subTest(return_tuple=return_tuple):
        received.clear()
        compiled = RecordingCompiled(return_tuple=return_tuple)
        adapter = bench_torch.make_flux3_adapter(
            torch, compiled, {'flow_map': True}, torch.bfloat16, 'meta'
        )
        self.assertEqual(
            [
                'hidden_states',
                'encoder_hidden_states',
                'timestep',
                'img_ids',
                'txt_ids',
                'target_timestep',
                'return_dict',
            ],
            list(inspect.signature(adapter.forward).parameters),
        )
        self.assertEqual(torch.bfloat16, adapter.dtype)
        self.assertEqual({'flow_map': True}, adapter.config)
        self.assertEqual(torch.device('meta'), adapter.device)

        hidden_states = torch.zeros(
            (1, 128, 4), dtype=torch.bfloat16
        ).transpose(1, 2)
        self.assertFalse(hidden_states.is_contiguous())
        result = adapter(
            hidden_states=hidden_states,
            encoder_hidden_states=torch.zeros((1, 80, 8), dtype=torch.bfloat16),
            timestep=torch.tensor(0.5, dtype=torch.bfloat16).expand(1),
            img_ids=torch.zeros((4, 4), dtype=torch.float32),
            txt_ids=torch.zeros((80, 4), dtype=torch.float32),
            target_timestep=torch.tensor([0.25], dtype=torch.bfloat16),
            return_dict=False,
        )
        self.assertIsInstance(result, tuple)
        self.assertEqual(1, len(result))
        self.assertEqual((1, 4, 128), tuple(result[0].shape))
        self.assertEqual(1, len(received))
        self.assertEqual(bench_torch.FLUX3_TRANSFORMER_INPUTS, set(received[0]))

        with self.assertRaises(NotImplementedError):
          adapter(
              hidden_states=hidden_states,
              encoder_hidden_states=torch.zeros(
                  (1, 80, 8), dtype=torch.bfloat16
              ),
              timestep=torch.tensor([0.5], dtype=torch.bfloat16),
              img_ids=torch.zeros((4, 4), dtype=torch.float32),
              txt_ids=torch.zeros((80, 4), dtype=torch.float32),
              target_timestep=torch.tensor([0.25], dtype=torch.bfloat16),
              return_dict=True,
          )
        with self.assertRaises(ValueError):
          adapter(
              hidden_states=hidden_states,
              encoder_hidden_states=torch.zeros(
                  (1, 80, 8), dtype=torch.bfloat16
              ),
              timestep=torch.tensor([0.5], dtype=torch.bfloat16),
              img_ids=torch.zeros((4, 4), dtype=torch.float32),
              txt_ids=torch.zeros((80, 4), dtype=torch.float32),
              target_timestep=None,
              return_dict=False,
          )

  def _run_flux3_trt(
      self,
      argv: list[str],
      stub_env: _Flux3StubEnv,
      *,
      nv_stub: Any = None,
      compile_mode: str = 'wrapped',
      device: str = 'meta',
  ) -> tuple[int, str, str, dict[str, Any]]:
    """Runs FLUX.3 trt_fp16 against real torch.export + stub torch_tensorrt."""
    nv = nv_stub or bench_torch.load_nv_module(self.nv_demo_dir)
    info: dict[str, Any] = {
        'nv': nv,
        'compile_calls': [],
        'compiled_modules': [],
        'compiled_forward_calls': [],
        'option_calls': [],
    }
    original_options = nv.torchtrt_compile_options
    original_configure_cache = nv.configure_runtime_cache

    def recording_options(engine_cache_dir, *, enable_weight_streaming):
      info['option_calls'].append({
          'engine_cache_dir': engine_cache_dir,
          'enable_weight_streaming': enable_weight_streaming,
      })
      return original_options(
          engine_cache_dir, enable_weight_streaming=enable_weight_streaming
      )

    def recording_configure_cache(compiled, runtime_cache_path):
      if stub_env.record_runtime_events:
        pipe = stub_env.pipes[-1] if stub_env.pipes else None
        stub_env.events.append((
            'configure_runtime_cache',
            {
                'path': runtime_cache_path,
                'compiled_class': type(compiled).__name__,
                'transformer_class': (
                    type(pipe.transformer).__name__ if pipe else None
                ),
            },
        ))
      return original_configure_cache(compiled, runtime_cache_path)

    class RecordingEngineWrapper(torch.nn.Module):

      def __init__(self, include_engine: bool):
        super().__init__()
        self.engine = nv.TorchTensorRTModule() if include_engine else None

      def forward(self, **kwargs):
        pipe = stub_env.pipes[-1] if stub_env.pipes else None
        info['compiled_forward_calls'].append({
            'keys': list(kwargs),
            'text_encoder_device': pipe.text_encoder.device if pipe else None,
            'vae_device': pipe.vae.device if pipe else None,
        })
        if stub_env.record_runtime_events:
          stub_env.events.append((
              'compiled_call',
              {
                  'keys': list(kwargs),
                  'text_encoder_device': (
                      pipe.text_encoder.device if pipe else None
                  ),
                  'vae_device': pipe.vae.device if pipe else None,
              },
          ))
        return kwargs['hidden_states']

    class RecordingBareEngine(nv.TorchTensorRTModule):

      def forward(self, *args, **kwargs):
        pipe = stub_env.pipes[-1] if stub_env.pipes else None
        info['compiled_forward_calls'].append({
            'n_positional': len(args),
            'keys': list(kwargs),
            'text_encoder_device': pipe.text_encoder.device if pipe else None,
            'vae_device': pipe.vae.device if pipe else None,
        })
        if stub_env.record_runtime_events:
          stub_env.events.append((
              'compiled_call',
              {
                  'n_positional': len(args),
                  'text_encoder_device': (
                      pipe.text_encoder.device if pipe else None
                  ),
                  'vae_device': pipe.vae.device if pipe else None,
              },
          ))
        return super().forward(*args, **kwargs)

    def fake_compile(exported, *, arg_inputs, kwarg_inputs, **options):
      pipe = stub_env.pipes[-1] if stub_env.pipes else None
      record = {
          'exported': exported,
          'arg_inputs': arg_inputs,
          'kwarg_inputs': kwarg_inputs,
          'kwarg_keys': list(kwarg_inputs),
          'options': dict(options),
          'text_encoder_device': pipe.text_encoder.device if pipe else None,
          'vae_device': pipe.vae.device if pipe else None,
      }
      info['compile_calls'].append(record)
      if stub_env.record_runtime_events:
        stub_env.events.append(('compile', record))
      if compile_mode == 'bare':
        module: Any = RecordingBareEngine()
      elif compile_mode == 'no_engine':
        module = RecordingEngineWrapper(include_engine=False)
      else:
        module = RecordingEngineWrapper(include_engine=True)
      info['compiled_modules'].append(module)
      return module

    real_export = torch.export.export

    def recording_export(module, args=(), kwargs=None, strict=True):
      pipe = stub_env.pipes[-1] if stub_env.pipes else None
      if stub_env.record_runtime_events:
        stub_env.events.append((
            'export',
            {
                'text_encoder_device': (
                    pipe.text_encoder.device if pipe else None
                ),
                'vae_device': pipe.vae.device if pipe else None,
            },
        ))
      return real_export(module, args=args, kwargs=kwargs, strict=strict)

    fake_torch_tensorrt = types.SimpleNamespace(
        dynamo=types.SimpleNamespace(compile=fake_compile)
    )

    def import_module(name: str) -> Any:
      if name == 'torch':
        return torch
      if name == 'diffusers':
        return stub_env.diffusers
      if name == 'torch_tensorrt':
        return fake_torch_tensorrt
      if name == 'torch_tensorrt.dynamo.runtime':
        return types.SimpleNamespace(TorchTensorRTModule=nv.TorchTensorRTModule)
      raise ImportError(name)

    def factory(args: argparse.Namespace, plan: bench_torch.Plan):
      return bench_torch.TorchBackend(
          plan,
          nv_demo_dir=args.nv_demo_dir,
          cache_dir=args.cache_dir,
          device=device,
          import_module=import_module,
          nv_module_loader=lambda directory: nv,
      )

    with (
        mock.patch.object(nv, 'torchtrt_compile_options', recording_options),
        mock.patch.object(
            nv, 'configure_runtime_cache', recording_configure_cache
        ),
        mock.patch.object(torch.export, 'export', recording_export),
    ):
      status, stdout, stderr = self.run_main(argv, factory)
    return status, stdout, stderr, info

  def test_flux3_trt_fp16_sequence_offload_and_adapter(self):
    # X16
    stub_env = _Flux3StubEnv(record_runtime_events=True)
    status, _, stderr, info = self._run_flux3_trt(
        self.flux3_argv('trt_fp16'), stub_env, device='meta'
    )
    self.assertEqual(0, status, stderr)
    result = t2i_result.load_result(os.path.join(self.out_dir, 'result.json'))
    prompts = t2i_protocol.load_prompts(t2i_testing.PROMPTS_PATH)
    self.assertEqual(1, len(stub_env.pipes))
    pipe = stub_env.pipes[0]

    # Verify exact sequence of phases and offload state before generation.
    first_gen = next(
        idx
        for idx, (name, payload) in enumerate(stub_env.events)
        if name == 'pipe_call' and payload['index'] == 1
    )
    prefix = stub_env.events[:first_gen]
    self.assertEqual(
        [
            'Flux3DistilledAutoBlocks',
            'sub_blocks.pop',
            'init_pipeline',
            'load_components',
            'pipe.to',
            'set_progress_bar_config',
            'pipe_call',
            'text_encoder.to',
            'vae.to',
            'export',
            'compile',
            'configure_runtime_cache',
            'text_encoder.to',
            'vae.to',
            'compiled_call',
        ],
        [name for name, _ in prefix],
    )
    capture_event = prefix[6][1]
    self.assertEqual(0, capture_event['index'])
    self.assertEqual(1, capture_event['steps'])
    self.assertEqual(prompts[0], capture_event['prompt'])
    self.assertFalse(capture_event['has_latents'])

    # Offloaded to CPU during export and compile.
    self.assertEqual('cpu', prefix[7][1])
    self.assertEqual('cpu', prefix[8][1])
    self.assertEqual(
        {'text_encoder_device': 'cpu', 'vae_device': 'cpu'}, prefix[9][1]
    )
    compile_call = info['compile_calls'][0]
    self.assertEqual('cpu', compile_call['text_encoder_device'])
    self.assertEqual('cpu', compile_call['vae_device'])
    self.assertEqual((), compile_call['arg_inputs'])
    self.assertEqual(
        bench_torch.FLUX3_TRANSFORMER_INPUTS, set(compile_call['kwarg_inputs'])
    )
    self.assertEqual(
        {
            'immutable_weights': True,
            'enable_weight_streaming': False,
            'engine_cache_dir': None,
        },
        compile_call['options'],
    )
    self.assertEqual(
        [{'engine_cache_dir': None, 'enable_weight_streaming': False}],
        info['option_calls'],
    )

    # Adapter was installed before configure_runtime_cache.
    cache_event = prefix[11][1]
    self.assertEqual(
        'CompiledFlux3Transformer', cache_event['transformer_class']
    )
    self.assertEqual(
        pathlib.Path(self.cache_dir, 'nv', 'runtime.cache'),
        cache_event['path'],
    )

    # Restored to device before JIT and every generation call.
    self.assertEqual('meta', prefix[12][1])
    self.assertEqual('meta', prefix[13][1])
    jit_event = prefix[14][1]
    self.assertEqual('meta', jit_event['text_encoder_device'])
    self.assertEqual('meta', jit_event['vae_device'])
    self.assertEqual(
        bench_torch.FLUX3_TRANSFORMER_INPUTS, set(jit_event['keys'])
    )

    gen_events = [
        payload
        for name, payload in stub_env.events[first_gen:]
        if name == 'pipe_call'
    ]
    self.assertEqual(12, len(gen_events))
    for gen in gen_events:
      self.assertEqual('meta', gen['text_encoder_device'])
      self.assertEqual('meta', gen['vae_device'])
      self.assertEqual('CompiledFlux3Transformer', gen['transformer_class'])
      self.assertTrue(gen['has_latents'])

    # All generation calls reached the adapter with img_ids and txt_ids.
    self.assertEqual(1 + 12 * 16, len(pipe.transformer_call_keys))
    for keys in pipe.transformer_call_keys:
      self.assertIn('img_ids', keys)
      self.assertIn('txt_ids', keys)
    self.assertEqual(1 + 12 * 16, len(info['compiled_forward_calls']))

    # Result fields and NVIDIA's FLUX.2 demo class never instantiated.
    self.assertEqual(
        [], [call for call in info['nv'].CALLS if call[0] == 'init']
    )
    init = result['init']
    for key in ('export_ms', 'compile_ms', 'jit_ms'):
      self.assertIsInstance(init[key], (int, float), key)
      self.assertGreaterEqual(init[key], 0.0, key)
    self.assertEqual(1, init['trt_engine_modules'])
    self.assertEqual(
        bench_torch.FLUX3_COMPILE_OFFLOAD,
        result['config']['settings']['compile_offload'],
    )
    self.assertEqual(
        {
            'immutable_weights': True,
            'enable_weight_streaming': False,
            'engine_cache_dir': None,
        },
        result['config']['settings']['torchtrt_compile_options'],
    )
    self.assertEqual('bf16', result['config']['precision']['transformer'])

  def test_flux3_trt_fp16_bare_engine_vs_wrapped_module(self):
    # X17
    bare_dir = os.path.join(self.tmp, 'runs', 'f3_bare')
    bare_env = _Flux3StubEnv()
    argv = self.flux3_argv('trt_fp16')
    argv[argv.index('--out_dir') + 1] = bare_dir
    status, _, stderr, bare_info = self._run_flux3_trt(
        argv, bare_env, compile_mode='bare'
    )
    self.assertEqual(0, status, stderr)
    self.assertEqual(1, len(bare_env.pipes))
    bare_pipe = bare_env.pipes[0]
    compiled = bare_pipe.transformer.compiled
    self.assertIsInstance(compiled, bare_info['nv']._KeywordEngine)
    self.assertEqual(
        bare_info['compile_calls'][0]['kwarg_keys'], compiled.input_names
    )
    self.assertEqual(1 + 12 * 16, len(compiled.positional_calls))

    wrapped_dir = os.path.join(self.tmp, 'runs', 'f3_wrapped')
    wrapped_env = _Flux3StubEnv()
    argv = self.flux3_argv('trt_fp16')
    argv[argv.index('--out_dir') + 1] = wrapped_dir
    status, _, stderr, wrapped_info = self._run_flux3_trt(
        argv, wrapped_env, compile_mode='wrapped'
    )
    self.assertEqual(0, status, stderr)
    self.assertEqual(1, len(wrapped_env.pipes))
    wrapped_pipe = wrapped_env.pipes[0]
    self.assertIs(
        wrapped_info['compiled_modules'][0], wrapped_pipe.transformer.compiled
    )
    self.assertNotIsInstance(
        wrapped_pipe.transformer.compiled, wrapped_info['nv']._KeywordEngine
    )

  def test_flux3_trt_fp16_no_engine_module_fails_init(self):
    # X18
    stub_env = _Flux3StubEnv()
    status, _, _, _ = self._run_flux3_trt(
        self.flux3_argv('trt_fp16'), stub_env, compile_mode='no_engine'
    )
    self.assertEqual(4, status)
    result = self.result()
    self.assertEqual([], t2i_result.validate(result))
    self.assertEqual('init', result['error']['phase'])
    self.assertIn('no TensorRT engine module', result['error']['message'])

  def test_flux3_trt_fp16_capture_validation_errors(self):
    # X19: wrong token window during capture.
    tokens_dir = os.path.join(self.tmp, 'runs', 'f3_bad_tokens')
    argv = self.flux3_argv('trt_fp16')
    argv[argv.index('--out_dir') + 1] = tokens_dir
    status, _, _, _ = self._run_flux3_trt(
        argv, _Flux3StubEnv(text_tokens_by_call={0: 160})
    )
    self.assertEqual(4, status)
    failed = self.result(tokens_dir)
    self.assertEqual([], t2i_result.validate(failed))
    self.assertEqual('init', failed['error']['phase'])
    self.assertIn('160', failed['error']['message'])
    self.assertIn('80', failed['error']['message'])

    # X19: unexpected transformer input name during capture.
    extra_dir = os.path.join(self.tmp, 'runs', 'f3_bad_input')
    argv = self.flux3_argv('trt_fp16')
    argv[argv.index('--out_dir') + 1] = extra_dir
    status, _, _, _ = self._run_flux3_trt(
        argv,
        _Flux3StubEnv(
            extra_transformer_inputs={'unexpected_tensor': torch.zeros(1)}
        ),
    )
    self.assertEqual(4, status)
    failed = self.result(extra_dir)
    self.assertEqual([], t2i_result.validate(failed))
    self.assertEqual('init', failed['error']['phase'])
    self.assertIn('unexpected_tensor', failed['error']['message'])
    self.assertIn('hidden_states', failed['error']['message'])

  def test_flux3_trt_fp16_teardown_and_runtime_cache(self):
    # X20
    runtime_cache = os.path.join('nv', 'runtime.cache')
    cold_dir = os.path.join(self.tmp, 'runs', 'f3_cold')
    argv = self.flux3_argv('trt_fp16')
    argv[argv.index('--out_dir') + 1] = cold_dir
    cold_env = _Flux3StubEnv()
    status, _, stderr, _ = self._run_flux3_trt(argv, cold_env)
    self.assertEqual(0, status, stderr)
    cold = t2i_result.load_result(os.path.join(cold_dir, 'result.json'))
    self.assertIn(
        {'path': runtime_cache, 'bytes': len('jit kernels')},
        cold['cache']['files_after'],
    )
    self.assertNotIn('RUNTIME_CACHE_NOT_SAVED', cold['warnings'])
    self.assertNotIn('step', vars(cold_env.pipes[0].scheduler))

    # Warm run is accepted.
    warm_dir = os.path.join(self.tmp, 'runs', 'f3_warm')
    argv = self.flux3_argv('trt_fp16', '--cache_state', 'warm')
    argv[argv.index('--out_dir') + 1] = warm_dir
    warm_env = _Flux3StubEnv()
    status, _, stderr, _ = self._run_flux3_trt(argv, warm_env)
    self.assertEqual(0, status, stderr)
    warm = t2i_result.load_result(os.path.join(warm_dir, 'result.json'))
    self.assertIn(
        {'path': runtime_cache, 'bytes': len('jit kernels')},
        warm['cache']['files_before'],
    )
    self.assertNotIn('step', vars(warm_env.pipes[0].scheduler))

    # --runtime_cache off passes None to configure_runtime_cache.
    off_dir = os.path.join(self.tmp, 'runs', 'f3_rc_off')
    off_cache = os.path.join(self.tmp, 'cache', 'f3_rc_off')
    argv = self.flux3_argv('trt_fp16', '--runtime_cache', 'off')
    argv[argv.index('--out_dir') + 1] = off_dir
    argv[argv.index('--cache_dir') + 1] = off_cache
    status, _, stderr, off_info = self._run_flux3_trt(argv, _Flux3StubEnv())
    self.assertEqual(0, status, stderr)
    cache_calls = [
        payload
        for name, payload in off_info['nv'].CALLS
        if name == 'configure_runtime_cache'
    ]
    self.assertEqual([None], [call['path'] for call in cache_calls])

  def test_flux3_trt_fp16_weight_streaming_and_engine_cache(self):
    # X21
    argv = self.flux3_argv(
        'trt_fp16',
        '--weight_streaming_budget', '0.5',
        '--engine_cache', 'on',
    )  # pyformat: disable
    status, _, stderr, info = self._run_flux3_trt(argv, _Flux3StubEnv())
    self.assertEqual(0, status, stderr)
    expected_engine_cache = pathlib.Path(
        self.cache_dir, 'nv', 'torchtrt_engines', 'flux3', 'bf16'
    )
    self.assertEqual(
        [{
            'engine_cache_dir': expected_engine_cache,
            'enable_weight_streaming': True,
        }],
        info['option_calls'],
    )
    ws_calls = [
        payload
        for name, payload in info['nv'].CALLS
        if name == 'configure_weight_streaming'
    ]
    self.assertEqual(1, len(ws_calls))
    self.assertEqual(0.5, ws_calls[0]['budget'])
    result = t2i_result.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assertEqual(
        {'budget': 0.5, 'applied': True},
        result['config']['settings']['nv_weight_streaming'],
    )
    self.assertEqual(
        str(expected_engine_cache),
        result['config']['settings']['torchtrt_compile_options'][
            'engine_cache_dir'
        ],
    )


if __name__ == '__main__':
  unittest.main()
