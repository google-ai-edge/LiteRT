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
import datetime
import importlib.util
import io
import json
import logging
import math
import os
import re
import runpy
import sys
import tempfile
import textwrap
import types
from typing import Any
import unittest
from unittest import mock

import numpy as np
from PIL import Image
import torch

from litert.vendors.nvidia.benchmark.video.seedvr2 import bench_seedvr2_torch as bench
from litert.vendors.nvidia.benchmark.video.seedvr2 import protocol
from litert.vendors.nvidia.benchmark.video.seedvr2 import result as result_lib
from litert.vendors.nvidia.benchmark.video.seedvr2 import testing
from litert.vendors.nvidia.benchmark.video.seedvr2 import timing as timing_lib

_SCALE = 0.9152
_CONFIG_ID = 'torch-eager-seedvr2-3b-t5_32x32-test-none'

# A stand-in for the upstream checkout that the real backend can import. It
# has the interfaces of the upstream files the backend touches, and it
# imports the two kernel packages the way upstream does.
_FAKE_COLOR_FIX = textwrap.dedent("""\
    CALLS = []


    def wavelet_reconstruction(sample, reference):
      CALLS.append({
          'sample': (tuple(sample.shape), str(sample.device)),
          'reference': (tuple(reference.shape), str(reference.device)),
      })
      # Recognisable: the output is half the reference, whatever the sample.
      return reference.to(sample.dtype) * 0.5 + sample * 0.0
""")

_FAKE_UPSTREAM = {
    'common/__init__.py': '',
    'common/config.py': textwrap.dedent("""\
        import os
        import types

        LOADS = []


        class VaeConfig:

          def __init__(self):
            self.dtype = 'float32'
            self.scaling_factor = 0.9152
            self.checkpoint = './ckpts/ema_vae.pth'
            self.memory_limit = {'conv_max_mem': 0.5, 'norm_max_mem': 0.5}

          def get(self, key, default=None):
            return getattr(self, key, default)


        def load_config(path):
          LOADS.append((path, os.getcwd()))
          return types.SimpleNamespace(
              vae=VaeConfig(),
              diffusion=types.SimpleNamespace(
                  cfg=types.SimpleNamespace(scale=7.5, rescale=0.7),
                  timesteps=types.SimpleNamespace(
                      sampling=types.SimpleNamespace(steps=50)
                  ),
              ),
          )
    """),
    'common/distributed/__init__.py': (
        """
import os

import torch

CALLS = []


def get_device():
  return torch.device('cpu')


def init_torch(cudnn_benchmark=True, timeout=None):
  CALLS.append({
      'cudnn_benchmark': cudnn_benchmark,
      'timeout': timeout,
      'MASTER_ADDR': os.environ.get('MASTER_ADDR'),
      'MASTER_PORT': os.environ.get('MASTER_PORT'),
  })
"""
    ),
    'models/__init__.py': '',
    'models/dit_v2/__init__.py': '',
    'models/dit_v2/rope.py': (
        """
from functools import lru_cache
import types

import torch


class NaMMRotaryEmbedding3d(torch.nn.Module):

  def __init__(self, dim=12):
    super().__init__()
    self.dim = dim
    self.rope = types.SimpleNamespace(freqs_for='lang')
    self.register_buffer('freqs', torch.arange(dim, dtype=torch.float32))
    self.calls = []

  @lru_cache(maxsize=128)
  def get_axial_freqs(self, *dims):
    self.calls.append(dims)
    grids = torch.meshgrid(
        *[torch.arange(d, dtype=torch.float32) for d in dims], indexing='ij'
    )
    if len(dims) == 3:
      return torch.stack(grids, dim=-1)
    return grids[0].unsqueeze(-1)

  def get_freqs(self, vid_shape, txt_shape):
    vid_freqs = self.get_axial_freqs(1024, 128, 128)
    txt_freqs = self.get_axial_freqs(1024)
    vid_freq_list, txt_freq_list = [], []
    for (f, h, w), l in zip(vid_shape.tolist(), txt_shape[:, 0].tolist()):
      vid_freq = vid_freqs[l : l + f, :h, :w].reshape(-1, vid_freqs.size(-1))
      txt_freq = txt_freqs[:l].repeat(1, 3).reshape(-1, vid_freqs.size(-1))
      vid_freq_list.append(vid_freq)
      txt_freq_list.append(txt_freq)
    return torch.cat(vid_freq_list, dim=0), torch.cat(txt_freq_list, dim=0)
"""
    ),
    'projects/__init__.py': '',
    'projects/video_diffusion_sr/__init__.py': '',
    'projects/video_diffusion_sr/infer.py': (
        """
import collections

import torch

from apex.normalization import FusedLayerNorm
from apex.normalization import FusedRMSNorm
from common.distributed import get_device
from flash_attn import flash_attn_varlen_func
from models.dit_v2.rope import NaMMRotaryEmbedding3d

INSTANCES = []
KERNELS = (flash_attn_varlen_func, FusedRMSNorm, FusedLayerNorm)
Encoded = collections.namedtuple('Encoded', ['latent', 'posterior'])


class Posterior:

  def __init__(self, mean):
    self.mean = mean
    self.std = torch.full_like(mean, 0.5)

  def mode(self):
    return self.mean


class Vae(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.gain = torch.nn.Parameter(torch.ones(()))
    self.memory_limit = None
    self.slicing = None

  def set_memory_limit(self, conv_max_mem, norm_max_mem):
    self.memory_limit = (conv_max_mem, norm_max_mem)

  def preprocess(self, x):
    assert x.ndim == 4 or x.size(2) % 4 == 1
    return x

  def encode(self, x):
    frames = (x.shape[2] - 1) // 4 + 1
    pooled = torch.nn.functional.adaptive_avg_pool3d(
        x.float(), (frames, x.shape[3] // 8, x.shape[4] // 8)
    )
    mean = pooled.mean(dim=1, keepdim=True).repeat(1, 16, 1, 1, 1)
    return Encoded(mean, Posterior(mean))


class Dit(torch.nn.Module):

  def __init__(self, log=None):
    super().__init__()
    self.norm = FusedRMSNorm(4)
    self.rope = NaMMRotaryEmbedding3d(dim=12)
    self._log = log

  def to(self, *args, **kwargs):
    if self._log is not None:
      self._log.append(
          ('dit.to', str(args[0]) if args else '', self.norm.weight.dtype)
      )
    return super().to(*args, **kwargs)


class VideoDiffusionInfer:

  def __init__(self, config):
    self.config = config
    self.calls = []
    INSTANCES.append(self)

  def configure_dit_model(self, device='cpu', checkpoint=None):
    self.calls.append(('dit', device, checkpoint))
    self.dit = Dit(log=self.calls)

  def configure_vae_model(self):
    self.calls.append(('vae', self.config.vae.checkpoint))
    self.vae = Vae()

  def configure_diffusion(self):
    diffusion = self.config.diffusion
    self.calls.append((
        'diffusion',
        diffusion.cfg.scale,
        diffusion.cfg.rescale,
        diffusion.timesteps.sampling.steps,
    ))

  def get_condition(self, latent, latent_blur, task):
    t, h, w, c = latent.shape
    cond = torch.zeros([t, h, w, c + 1], dtype=latent.dtype)
    cond[:, ..., :-1] = latent_blur[:]
    cond[:, ..., -1:] = 1.0
    return cond

  def inference(
      self, noises, conditions, texts_pos, texts_neg, cfg_scale=None,
      dit_offload=False,
  ):
    self.calls.append((
        'inference',
        dit_offload,
        texts_pos[0],
        texts_neg[0],
        float(noises[0][0, 0, 0, 0]),
        float(conditions[0][0, 0, 0, 0]),
    ))
    latent = conditions[0][..., :-1] + 0.01 * noises[0]
    if dit_offload:
      self.dit.to('cpu')
    self.vae.to(get_device())
    samples = self.vae_decode([latent])
    if dit_offload:
      self.dit.to(get_device())
    return samples

  def vae_decode(self, latents):
    latent = latents[0] / self.config.vae.scaling_factor
    t, h, w, _ = latent.shape
    frames = (t - 1) * 4 + 1
    grid = torch.nn.functional.interpolate(
        latent.mean(dim=-1)[None, None].float(),
        size=(frames, h * 8, w * 8),
        mode='nearest',
    )[0, 0]
    ramp = torch.linspace(-0.8, 0.8, h * 8)[None, :, None]
    # Bounded, so that no latent decodes to a flat clip.
    return [(torch.tanh(grid) * 0.4 + ramp)[None].repeat(3, 1, 1, 1)]
"""
    ),
}


def _naive_attention(q, k, v, cu_q, cu_k):
  """Per-segment softmax(q k^T / sqrt(d)) v, one head at a time."""
  out = torch.zeros(q.shape[0], q.shape[1], v.shape[2], dtype=torch.float64)
  for segment in range(len(cu_q) - 1):
    rows_q = slice(cu_q[segment], cu_q[segment + 1])
    rows_k = slice(cu_k[segment], cu_k[segment + 1])
    for head in range(q.shape[1]):
      scores = (
          q[rows_q, head].double() @ k[rows_k, head].double().T
      ) / math.sqrt(q.shape[2])
      out[rows_q, head] = (
          torch.softmax(scores, dim=-1) @ v[rows_k, head].double()
      )
  return out


def _packed(cu_q, cu_k, heads=3, dim=4, dtype=torch.float32, seed=0):
  generator = torch.Generator().manual_seed(seed)
  q = torch.randn(cu_q[-1], heads, dim, generator=generator, dtype=dtype)
  k = torch.randn(cu_k[-1], heads, dim, generator=generator, dtype=dtype)
  v = torch.randn(cu_k[-1], heads, dim, generator=generator, dtype=dtype)
  return q, k, v


class AttentionShimTest(unittest.TestCase):

  def _check(self, cu_q, cu_k, **kwargs):
    q, k, v = _packed(cu_q, cu_k)
    out = bench.flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=torch.tensor(cu_q, dtype=torch.int32),
        cu_seqlens_k=torch.tensor(cu_k, dtype=torch.int32),
        **kwargs,
    )
    self.assertEqual(q.shape, out.shape)
    self.assertEqual(q.dtype, out.dtype)
    expected = _naive_attention(q, k, v, cu_q, cu_k)
    self.assertLess(float((out.double() - expected).abs().max()), 1e-5)
    return out

  def test_equal_segment_lengths(self):
    self._check([0, 5, 10, 15], [0, 5, 10, 15])

  def test_unequal_segment_lengths(self):
    self._check([0, 2, 9, 12, 13], [0, 2, 9, 12, 13])

  def test_query_and_key_lengths_differ(self):
    self._check([0, 4, 6, 12], [0, 3, 10, 12])

  def test_one_segment(self):
    self._check([0, 7], [0, 7])

  def test_segments_of_one_length_that_are_not_adjacent(self):
    # Lengths 3, 5, 3, 5: two groups, each gathered from two places.
    out = self._check([0, 3, 8, 11, 16], [0, 3, 8, 11, 16])
    self.assertFalse(bool(torch.isnan(out).any()))

  def test_flash_attn_keyword_arguments_are_accepted(self):
    self._check(
        [0, 4, 8],
        [0, 4, 8],
        max_seqlen_q=4,
        max_seqlen_k=4,
        deterministic=True,
        dropout_p=0.0,
    )

  def test_output_keeps_the_order_of_the_queries(self):
    # Each segment sees one key whose value is its own index: every query row
    # of segment i must come back as i.
    cu = [0, 2, 3, 7]
    q = torch.randn(7, 1, 4)
    k = torch.randn(3, 1, 4)
    v = torch.arange(3.0).reshape(3, 1, 1).repeat(1, 1, 4)
    out = bench.flash_attn_varlen_func(
        q, k, v, torch.tensor(cu), torch.tensor([0, 1, 2, 3])
    )
    self.assertEqual([0.0, 0.0, 1.0, 2.0, 2.0, 2.0, 2.0], out[:, 0, 0].tolist())

  def test_dtype_of_the_queries_is_kept(self):
    for dtype in (torch.float64, torch.bfloat16):
      q, k, v = _packed([0, 3, 6], [0, 3, 6], dtype=dtype)
      out = bench.flash_attn_varlen_func(
          q, k, v, torch.tensor([0, 3, 6]), torch.tensor([0, 3, 6])
      )
      self.assertEqual(dtype, out.dtype)

  def test_segment_counts_must_match(self):
    q, k, v = _packed([0, 3, 6], [0, 6])
    with self.assertRaisesRegex(ValueError, '2 query segments but 1 key'):
      bench.flash_attn_varlen_func(
          q, k, v, torch.tensor([0, 3, 6]), torch.tensor([0, 6])
      )


class NormShimTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    self.rms_norm, self.layer_norm = bench.make_norm_shims()

  def test_rms_norm_is_its_formula(self):
    norm = self.rms_norm(6, eps=1e-3)
    with torch.no_grad():
      norm.weight.copy_(torch.linspace(0.5, 2.0, 6))
    x = torch.randn(2, 5, 6, generator=torch.Generator().manual_seed(1))
    expected = (
        x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-3)
    ) * norm.weight
    self.assertTrue(torch.allclose(expected, norm(x), atol=1e-6))
    # Unit weight: every vector comes out with root mean square 1.
    unit = self.rms_norm(6, eps=0.0)(x)
    self.assertTrue(
        torch.allclose(unit.pow(2).mean(-1), torch.ones(2, 5), atol=1e-5)
    )

  def test_rms_norm_has_exactly_the_parameter_weight(self):
    norm = self.rms_norm(normalized_shape=8, eps=1e-5, elementwise_affine=True)
    self.assertEqual(['weight'], [name for name, _ in norm.named_parameters()])
    self.assertEqual(['weight'], list(norm.state_dict()))
    self.assertEqual((8,), tuple(norm.weight.shape))
    self.assertTrue(bool((norm.weight == 1).all()))
    self.assertEqual((8,), norm.normalized_shape)

  def test_rms_norm_without_affine_has_no_parameter(self):
    norm = self.rms_norm(4, elementwise_affine=False)
    self.assertEqual([], list(norm.parameters()))
    x = torch.full((1, 4), 3.0)
    self.assertTrue(torch.allclose(torch.ones(1, 4), norm(x), atol=1e-4))

  def test_rms_norm_computes_in_float32_and_returns_the_input_dtype(self):
    norm = self.rms_norm(4)
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.bfloat16)
    out = norm(x)
    self.assertEqual(torch.bfloat16, out.dtype)
    expected = x.float() * torch.rsqrt(
        x.float().pow(2).mean(-1, keepdim=True) + 1e-5
    )
    self.assertTrue(torch.equal(expected.to(torch.bfloat16), out))
    # Without float32 accumulation, 20.0**2 + 1.0 rounds to 400.0 in bf16
    # (output 2.0 instead of ~1.992), and 1e4**2 overflows fp16 to inf/nan.
    bf16_large = torch.tensor([[20.0, 1.0, 1.0, 1.0]], dtype=torch.bfloat16)
    bf16_out = norm(bf16_large)
    bf16_expected = (
        bf16_large.float()
        * torch.rsqrt(
            bf16_large.float().pow(2).mean(-1, keepdim=True) + 1e-5
        )
    ).to(torch.bfloat16)
    self.assertEqual(torch.bfloat16, bf16_out.dtype)
    self.assertTrue(torch.equal(bf16_expected, bf16_out))
    fp16_large = torch.full((1, 4), 1e4, dtype=torch.float16)
    fp16_out = norm(fp16_large)
    self.assertEqual(torch.float16, fp16_out.dtype)
    self.assertTrue(bool(torch.isfinite(fp16_out).all()))
    self.assertTrue(
        torch.allclose(
            torch.ones((1, 4), dtype=torch.float16), fp16_out, atol=1e-3
        )
    )

  def test_rms_norm_rejects_shapes_of_more_than_one_dimension(self):
    with self.assertRaisesRegex(ValueError, 'last dimension only'):
      self.rms_norm((2, 3))

  def test_layer_norm_is_torch_layer_norm(self):
    norm = self.layer_norm(
        normalized_shape=5, elementwise_affine=True, eps=1e-4
    )
    self.assertIsInstance(norm, torch.nn.LayerNorm)
    self.assertEqual(
        ['weight', 'bias'], [name for name, _ in norm.named_parameters()]
    )
    x = torch.randn(3, 5, generator=torch.Generator().manual_seed(2))
    self.assertTrue(torch.equal(torch.nn.LayerNorm(5, eps=1e-4)(x), norm(x)))


def _real_packages() -> dict[str, types.ModuleType]:
  """Modules that look like installed flash_attn and apex packages."""
  flash = types.ModuleType('flash_attn')
  setattr(flash, '__version__', '9.9.1')
  setattr(flash, 'flash_attn_varlen_func', lambda *args, **kwargs: 'real')
  apex = types.ModuleType('apex')
  setattr(apex, '__version__', '0.1')
  normalization = types.ModuleType('apex.normalization')
  setattr(normalization, 'FusedRMSNorm', object)
  setattr(normalization, 'FusedLayerNorm', object)
  setattr(apex, 'normalization', normalization)
  return {
      'flash_attn': flash,
      'apex': apex,
      'apex.normalization': normalization,
  }


class InstallKernelsTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    self.enterContext(mock.patch.dict(sys.modules))
    for name in ('flash_attn', 'apex', 'apex.normalization'):
      sys.modules.pop(name, None)

  def test_auto_without_the_packages_installs_both_shims(self):
    info = bench.install_kernels('auto')
    self.assertEqual('torch-sdpa (shim)', info.attention_kernel)
    self.assertEqual('torch (shim)', info.norm_kernel)
    self.assertTrue(info.shimmed)
    self.assertEqual(
        {'flash_attn': None, 'apex': None, 'apex.normalization': None},
        info.replaced,
    )
    # The import statements of the upstream files now succeed.
    with tempfile.TemporaryDirectory() as tmp:
      script = os.path.join(tmp, 'upstream_imports.py')
      with open(script, 'w', encoding='utf-8') as f:
        f.write(
            'from flash_attn import flash_attn_varlen_func\n'
            'from apex.normalization import FusedLayerNorm\n'
            'from apex.normalization import FusedRMSNorm\n'
        )
      upstream = runpy.run_path(script, run_name='__main__')
    self.assertIs(
        bench.flash_attn_varlen_func, upstream['flash_attn_varlen_func']
    )
    self.assertEqual(['weight'], list(upstream['FusedRMSNorm'](4).state_dict()))
    self.assertTrue(issubclass(upstream['FusedLayerNorm'], torch.nn.LayerNorm))
    bench.remove_kernels(info)
    for name in ('flash_attn', 'apex', 'apex.normalization'):
      self.assertNotIn(name, sys.modules)

  def test_auto_with_the_packages_uses_them(self):
    real = _real_packages()
    sys.modules.update(real)
    info = bench.install_kernels('auto')
    self.assertEqual('flash_attn 9.9.1', info.attention_kernel)
    self.assertEqual('apex 0.1', info.norm_kernel)
    self.assertFalse(info.shimmed)
    self.assertEqual({}, info.replaced)
    for name, module in real.items():
      self.assertIs(module, sys.modules[name])
    bench.remove_kernels(info)
    for name, module in real.items():
      self.assertIs(module, sys.modules[name])

  def test_auto_shims_only_the_missing_package(self):
    real = _real_packages()
    sys.modules['flash_attn'] = real['flash_attn']
    info = bench.install_kernels('auto')
    self.assertEqual('flash_attn 9.9.1', info.attention_kernel)
    self.assertEqual('torch (shim)', info.norm_kernel)
    self.assertTrue(info.shimmed)
    self.assertEqual({'apex', 'apex.normalization'}, set(info.replaced))
    self.assertIs(real['flash_attn'], sys.modules['flash_attn'])
    bench.remove_kernels(info)
    self.assertNotIn('apex', sys.modules)
    self.assertIs(real['flash_attn'], sys.modules['flash_attn'])

  def test_upstream_without_the_packages_fails(self):
    with self.assertRaisesRegex(
        ImportError, r"--kernels upstream needs \['flash_attn', 'apex'\]"
    ):
      bench.install_kernels('upstream')
    self.assertNotIn('flash_attn', sys.modules)
    sys.modules['flash_attn'] = _real_packages()['flash_attn']
    with self.assertRaisesRegex(ImportError, r"needs \['apex'\]"):
      bench.install_kernels('upstream')

  def test_upstream_with_the_packages_uses_them(self):
    sys.modules.update(_real_packages())
    info = bench.install_kernels('upstream')
    self.assertEqual(
        ('flash_attn 9.9.1', 'apex 0.1', False),
        (info.attention_kernel, info.norm_kernel, info.shimmed),
    )

  def test_shims_have_module_specs_for_find_spec(self):
    info = bench.install_kernels('shim')
    expected = (
        ('flash_attn', True),
        ('apex', True),
        ('apex.normalization', False),
    )
    for name, is_package in expected:
      with self.subTest(name=name):
        spec = importlib.util.find_spec(name)
        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertEqual(name, spec.name)
        if is_package:
          self.assertIsNotNone(spec.submodule_search_locations)
        else:
          self.assertIsNone(spec.submodule_search_locations)
    bench.remove_kernels(info)
    for name, _ in expected:
      self.assertNotIn(name, sys.modules)
    self.assertIsNone(importlib.util.find_spec('flash_attn'))
    self.assertIsNone(importlib.util.find_spec('apex'))
    with self.assertRaises(ModuleNotFoundError):
      importlib.util.find_spec('apex.normalization')


class _StandInRope(torch.nn.Module):
  """Index-wise stand-in for `NaMMRotaryEmbedding3d` with a call log."""

  def __init__(self, dim: int = 12, freqs_for: str = 'lang'):
    super().__init__()
    self.dim = dim
    self.rope = types.SimpleNamespace(freqs_for=freqs_for)
    self.calls: list[tuple[int, ...]] = []

  def get_axial_freqs(self, *dims: int) -> torch.Tensor:
    self.calls.append(dims)
    if self.rope.freqs_for == 'pixel':
      grids = torch.meshgrid(
          *[torch.linspace(-1.0, 1.0, d) for d in dims], indexing='ij'
      )
    else:
      grids = torch.meshgrid(
          *[torch.arange(d, dtype=torch.float32) for d in dims], indexing='ij'
      )
    if len(dims) == 3:
      return torch.stack(grids, dim=-1)
    return grids[0].unsqueeze(-1)


class BoundedRopeTest(unittest.TestCase):

  def _upstream_get_freqs(
      self, rope: _StandInRope, vid_shape: torch.Tensor, txt_shape: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    # Upstream algorithm with a large fixed table (32, 16, 16) / 32.
    vid_freqs = rope.get_axial_freqs(32, 16, 16)
    txt_freqs = rope.get_axial_freqs(32)
    vid_list, txt_list = [], []
    for (f, h, w), l in zip(vid_shape.tolist(), txt_shape[:, 0].tolist()):
      vid_list.append(
          vid_freqs[l : l + f, :h, :w].reshape(-1, vid_freqs.size(-1))
      )
      txt_list.append(
          txt_freqs[:l].repeat(1, 3).reshape(-1, vid_freqs.size(-1))
      )
    return torch.cat(vid_list, dim=0), torch.cat(txt_list, dim=0)

  def test_bounded_matches_upstream_and_requests_exact_maxima(self):
    vid_shape = torch.tensor([[2, 4, 3], [5, 2, 7], [1, 6, 4]])
    txt_shape = torch.tensor([[3], [8], [2]])
    upstream_rope = _StandInRope()
    expected_vid, expected_txt = self._upstream_get_freqs(
        upstream_rope, vid_shape, txt_shape
    )
    bounded_rope = _StandInRope()
    actual_vid, actual_txt = bench.bounded_get_freqs(
        bounded_rope, vid_shape, txt_shape
    )
    self.assertTrue(torch.equal(expected_vid, actual_vid))
    self.assertTrue(torch.equal(expected_txt, actual_txt))
    # Maxima over rows: max(l+f)=max(5,13,3)=13, max(h)=6, max(w)=7, max(l)=8.
    self.assertEqual([(13, 6, 7), (8,)], bounded_rope.calls)

  def test_bound_violations_raise_value_error(self):
    rope = _StandInRope()
    for vid, txt in (
        ([[1000, 4, 4]], [[25]]),  # l + f = 1025 > 1024
        ([[2, 129, 4]], [[3]]),  # h = 129 > 128
        ([[2, 4, 129]], [[3]]),  # w = 129 > 128
        ([[0, 4, 4]], [[1025]]),  # l = 1025 > 1024
        ([[-1, 4, 4]], [[3]]),
        ([], []),
    ):
      with self.subTest(vid=vid, txt=txt):
        vid_t = torch.tensor(vid, dtype=torch.long).reshape(-1, 3)
        txt_t = torch.tensor(txt, dtype=torch.long).reshape(-1, 1)
        with self.assertRaises(ValueError):
          bench.bounded_get_freqs(rope, vid_t, txt_t)

  def test_self_check_accepts_lang_and_rejects_size_dependent_tables(self):
    dit = torch.nn.Module()
    dit.add_module('rope', _StandInRope(freqs_for='lang'))
    bench.check_bounded_rope(_StandInRope, dit)

    pixel_dit = torch.nn.Module()
    pixel_dit.add_module('rope', _StandInRope(freqs_for='pixel'))
    with self.assertRaisesRegex(RuntimeError, 'freqs_for="lang"'):
      bench.check_bounded_rope(_StandInRope, pixel_dit)

    # Claims freqs_for='lang' but values still depend on requested size.
    class _LyingRope(_StandInRope):

      def get_axial_freqs(self, *dims: int) -> torch.Tensor:
        grids = torch.meshgrid(
            *[torch.linspace(-1.0, 1.0, d) for d in dims], indexing='ij'
        )
        return (
            torch.stack(grids, dim=-1)
            if len(dims) == 3
            else grids[0].unsqueeze(-1)
        )

    lying_dit = torch.nn.Module()
    lying_dit.add_module('rope', _LyingRope(freqs_for='lang'))
    with self.assertRaisesRegex(RuntimeError, 'depends on the requested'):
      bench.check_bounded_rope(_LyingRope, lying_dit)

    with self.assertRaisesRegex(RuntimeError, 'no NaMMRotaryEmbedding3d'):
      bench.check_bounded_rope(_StandInRope, torch.nn.Linear(2, 2))


class CastDitParametersTest(unittest.TestCase):

  def test_casts_only_floating_point_parameters_and_preserves_buffers(self):
    module = torch.nn.Module()
    module.register_parameter(
        'float_param', torch.nn.Parameter(torch.ones(4, dtype=torch.float32))
    )
    module.register_parameter(
        'int_param',
        torch.nn.Parameter(
            torch.arange(4, dtype=torch.int64), requires_grad=False
        ),
    )
    module.register_buffer(
        'rope_freqs', torch.arange(4, dtype=torch.float32)
    )
    bench.cast_dit_parameters_bf16(module)
    self.assertEqual(torch.bfloat16, module.float_param.dtype)
    self.assertEqual(torch.int64, module.int_param.dtype)
    self.assertEqual(torch.float32, module.rope_freqs.dtype)

  def test_shim_replaces_the_packages_and_puts_them_back(self):
    real = _real_packages()
    sys.modules.update(real)
    info = bench.install_kernels('shim')
    self.assertEqual('torch-sdpa (shim)', info.attention_kernel)
    self.assertEqual('torch (shim)', info.norm_kernel)
    self.assertIs(
        bench.flash_attn_varlen_func,
        sys.modules['flash_attn'].flash_attn_varlen_func,
    )
    self.assertIsNot(
        real['apex.normalization'], sys.modules['apex.normalization']
    )
    bench.remove_kernels(info)
    for name, module in real.items():
      self.assertIs(module, sys.modules[name])


class PadFramesTest(unittest.TestCase):

  def test_upstream_padding_table(self):
    for frames, padded in (
        (1, 1),
        (2, 5),
        (3, 5),
        (4, 5),
        (5, 5),
        (6, 9),
        (8, 9),
        (9, 9),
        (10, 13),
        (13, 13),
    ):
      with self.subTest(frames=frames):
        clip = (
            torch.arange(frames, dtype=torch.float32)
            .reshape(1, 1, frames, 1, 1)
            .repeat(1, 3, 1, 2, 2)
        )
        out = bench.pad_frames(clip)
        self.assertEqual((1, 3, padded, 2, 2), tuple(out.shape))
        # The original frames, then the last frame repeated.
        self.assertEqual(
            list(range(frames)) + [frames - 1] * (padded - frames),
            out[0, 0, :, 0, 0].tolist(),
        )
        if padded == frames:
          self.assertIs(clip, out)


class _Events:
  """What the fake upstream objects and the recorder saw, in order."""

  def __init__(self):
    self.log: list[str] = []

  def add(self, event: str) -> None:
    self.log.append(event)


class _FakeModule:
  """A model with the `.to()` of a torch module."""

  def __init__(self, name: str, events: _Events):
    self._name = name
    self._events = events

  def to(self, target: Any) -> '_FakeModule':
    self._events.add(f'{self._name}.to({target!r})')
    return self


class _FakePosterior:

  def __init__(self, mean: torch.Tensor):
    self.mean = mean
    self.std = torch.full_like(mean, 0.25)

  def mode(self) -> torch.Tensor:
    return self.mean


class _FakeVae(_FakeModule):
  """The VAE interfaces `restore_clip` uses, as upstream defines them."""

  def __init__(self, events: _Events):
    super().__init__('vae', events)
    self.encoded: list[dict[str, Any]] = []

  def preprocess(self, x: torch.Tensor) -> torch.Tensor:
    # As upstream: the frame count must be 4k + 1.
    assert x.ndim == 4 or x.size(2) % 4 == 1
    self._events.add('vae.preprocess')
    return x

  def encode(self, x: torch.Tensor) -> Any:
    self._events.add('vae.encode')
    self.encoded.append({
        'shape': tuple(x.shape),
        'dtype': x.dtype,
        'grad': torch.is_grad_enabled(),
        'autocast': torch.is_autocast_enabled('cpu'),
        'last_frame': x[0, 0, -1, 0, 0].item(),
    })
    frames = (x.shape[2] - 1) // 4 + 1
    shape = (1, 16, frames, x.shape[3] // 8, x.shape[4] // 8)
    mean = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
    return types.SimpleNamespace(
        latent=mean + 1000.0, posterior=_FakePosterior(mean / 100.0)
    )


class _FakeVaeConfig:

  def __init__(self, shifting_factor: float | None):
    self.dtype = 'float64'
    self.scaling_factor = _SCALE
    self._shifting_factor = shifting_factor

  def get(self, key: str, default: Any = None) -> Any:
    if key == 'shifting_factor' and self._shifting_factor is not None:
      return self._shifting_factor
    return default


class _FakeRunner:
  """Mirrors upstream's VideoDiffusionInfer for one clip."""

  def __init__(self, shifting_factor: float | None = None, fail: bool = False):
    self.events = _Events()
    self.dit = _FakeModule('dit', self.events)
    self.vae = _FakeVae(self.events)
    self.config = types.SimpleNamespace(vae=_FakeVaeConfig(shifting_factor))
    self.inferences: list[dict[str, Any]] = []
    self.conditions: list[dict[str, Any]] = []
    self._fail = fail

  def get_condition(
      self, latent: torch.Tensor, latent_blur: torch.Tensor, task: str
  ) -> torch.Tensor:
    # Upstream's get_condition for task 'sr'.
    self.events.add('get_condition')
    self.conditions.append(
        {'noise': latent, 'latent_blur': latent_blur, 'task': task}
    )
    t, h, w, c = latent.shape
    cond = torch.zeros([t, h, w, c + 1], dtype=latent.dtype)
    cond[:, ..., :-1] = latent_blur[:]
    cond[:, ..., -1:] = 1.0
    return cond

  def inference(
      self,
      noises: list[torch.Tensor],
      conditions: list[torch.Tensor],
      texts_pos: list[Any],
      texts_neg: list[Any],
      cfg_scale: float | None = None,
      dit_offload: bool = False,
  ) -> list[torch.Tensor]:
    self.events.add('inference')
    self.inferences.append({
        'noises': noises,
        'conditions': conditions,
        'texts_pos': texts_pos,
        'texts_neg': texts_neg,
        'cfg_scale': cfg_scale,
        'dit_offload': dit_offload,
        'grad': torch.is_grad_enabled(),
        'autocast': torch.is_autocast_enabled('cpu'),
        'autocast_dtype': torch.get_autocast_dtype('cpu'),
    })
    if self._fail:
      raise RuntimeError('CUDA out of memory (fake)')
    latents = [noises[0] - conditions[0][..., :-1]]
    # The device moves of upstream's inference().
    if dit_offload:
      self.dit.to('cpu')
    self.vae.to('get_device()')
    samples = self.vae_decode(latents)
    if dit_offload:
      self.dit.to('get_device()')
    return samples

  def vae_decode(self, latents: list[torch.Tensor]) -> list[torch.Tensor]:
    self.events.add('vae_decode')
    t, h, w, _ = latents[0].shape
    frames = (t - 1) * 4 + 1
    sample = (
        torch.arange(frames, dtype=torch.float32)
        .reshape(1, frames, 1, 1)
        .repeat(3, 1, h * 8, w * 8)
    )
    if frames == 1:
      # Upstream's decode drops the time axis of a single frame.
      return [sample[:, 0]]
    return [sample]


def _restore(
    runner: _FakeRunner,
    frames: int = 5,
    offload: str = 'none',
    vae_posterior: str = 'mode',
    move_log: list[float] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
  """Calls restore_clip on a 16x16 clip; returns its output and inputs."""
  clip = (
      torch.arange(frames, dtype=torch.float32)
      .reshape(1, 1, frames, 1, 1)
      .repeat(1, 3, 1, 16, 16)
  )
  latent_frames = (bench.pad_frames(clip).shape[2] - 1) // 4 + 1
  generator = torch.Generator().manual_seed(3)
  dit_noise = torch.randn(16, latent_frames, 2, 2, generator=generator)
  vae_eps = torch.randn(16, latent_frames, 2, 2, generator=generator)
  pos = torch.ones(2, 4)
  neg = torch.zeros(2, 4)
  recorder = timing_lib.StageRecorder(
      on_border=lambda border: runner.events.add(f'border:{border}')
  )
  sample = bench.restore_clip(
      runner,
      clip,
      dit_noise,
      vae_eps,
      pos,
      neg,
      device=torch.device('cpu'),
      recorder=recorder,
      offload=offload,
      vae_posterior=vae_posterior,
      move_log=move_log,
  )
  recorder.end()
  return sample, {
      'clip': clip,
      'dit_noise': dit_noise,
      'vae_eps': vae_eps,
      'pos': pos,
      'neg': neg,
  }


def _mean(latent_frames: int) -> torch.Tensor:
  """The posterior mean of `_FakeVae`, as `[t, h, w, c]`."""
  shape = (1, 16, latent_frames, 2, 2)
  mean = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
  return (mean / 100.0).permute(0, 2, 3, 4, 1)[0]


class RestoreClipTest(unittest.TestCase):

  def test_mode_takes_the_scaled_posterior_mean(self):
    runner = _FakeRunner()
    _restore(runner)
    latent = runner.conditions[0]['latent_blur']
    self.assertEqual((2, 2, 2, 16), tuple(latent.shape))
    self.assertTrue(torch.allclose(_mean(2) * _SCALE, latent))
    self.assertEqual('sr', runner.conditions[0]['task'])

  def test_sample_adds_the_canonical_noise_times_the_std(self):
    runner = _FakeRunner()
    _, inputs = _restore(runner, vae_posterior='sample')
    eps = inputs['vae_eps'].permute(1, 2, 3, 0)
    self.assertTrue(
        torch.allclose(
            (_mean(2) + 0.25 * eps) * _SCALE,
            runner.conditions[0]['latent_blur'],
        )
    )

  def test_mode_does_not_use_the_vae_noise(self):
    runner = _FakeRunner()
    clip = torch.zeros(1, 3, 5, 16, 16)
    recorder = timing_lib.StageRecorder()
    bench.restore_clip(
        runner,
        clip,
        torch.zeros(16, 2, 2, 2),
        None,
        None,
        None,
        device=torch.device('cpu'),
        recorder=recorder,
        offload='none',
        vae_posterior='mode',
    )
    recorder.end()

  def test_shifting_factor_of_the_configuration_is_applied(self):
    runner = _FakeRunner(shifting_factor=0.5)
    _restore(runner)
    self.assertTrue(
        torch.allclose(
            (_mean(2) - 0.5) * _SCALE, runner.conditions[0]['latent_blur']
        )
    )

  def test_input_goes_to_the_vae_in_its_dtype_without_grad_or_autocast(self):
    runner = _FakeRunner()
    _restore(runner)
    self.assertEqual(
        [{
            'shape': (1, 3, 5, 16, 16),
            'dtype': torch.float64,
            'grad': False,
            'autocast': False,
            'last_frame': 4.0,
        }],
        runner.vae.encoded,
    )

  def test_start_noise_is_the_slice_with_channels_last(self):
    runner = _FakeRunner()
    _, inputs = _restore(runner)
    noise = runner.conditions[0]['noise']
    self.assertEqual((2, 2, 2, 16), tuple(noise.shape))
    self.assertTrue(torch.equal(inputs['dit_noise'].permute(1, 2, 3, 0), noise))
    self.assertIs(noise, runner.inferences[0]['noises'][0])

  def test_condition_is_the_latent_and_a_channel_of_ones(self):
    runner = _FakeRunner()
    _restore(runner)
    condition = runner.inferences[0]['conditions'][0]
    self.assertEqual((2, 2, 2, 17), tuple(condition.shape))
    self.assertTrue(torch.allclose(_mean(2) * _SCALE, condition[..., :16]))
    self.assertTrue(bool((condition[..., 16] == 1.0).all()))

  def test_inference_runs_once_without_grad_under_bf16_autocast(self):
    for offload, dit_offload in (
        ('none', False),
        ('swap', False),
        ('upstream', True),
    ):
      with self.subTest(offload=offload):
        runner = _FakeRunner()
        _, inputs = _restore(runner, offload=offload, move_log=[])
        self.assertEqual(1, len(runner.inferences))
        call = runner.inferences[0]
        self.assertEqual(dit_offload, call['dit_offload'])
        self.assertFalse(call['grad'])
        self.assertTrue(call['autocast'])
        self.assertEqual(torch.bfloat16, call['autocast_dtype'])
        self.assertIsNone(call['cfg_scale'])
        self.assertEqual(1, len(call['noises']))
        self.assertEqual(1, len(call['conditions']))
        self.assertEqual(1, len(call['texts_pos']))
        self.assertIs(inputs['pos'], call['texts_pos'][0])
        self.assertIs(inputs['neg'], call['texts_neg'][0])
    self.assertFalse(torch.is_autocast_enabled('cpu'))
    self.assertTrue(torch.is_grad_enabled())

  def test_resident_models_are_not_moved_by_the_driver(self):
    runner = _FakeRunner()
    _restore(runner)
    # The one move is upstream's own: inference() always puts the VAE on the
    # device before it decodes. The driver adds none.
    self.assertEqual(
        ["vae.to('get_device()')"],
        [event for event in runner.events.log if '.to(' in event],
    )

  def test_upstream_offload_moves_the_models_as_the_upstream_script_does(self):
    runner = _FakeRunner()
    _restore(runner, offload='upstream', move_log=[])
    self.assertEqual(
        [
            'border:begin',
            # Upstream's generation loop, around the VAE encoder.
            "dit.to('cpu')",
            "vae.to(device(type='cpu'))",
            'vae.preprocess',
            'vae.encode',
            "vae.to('cpu')",
            "dit.to(device(type='cpu'))",
            'border:vae_encode',
            'get_condition',
            'inference',
            # Inside upstream's inference(dit_offload=True).
            "dit.to('cpu')",
            "vae.to('get_device()')",
            'border:dit',
            'vae_decode',
            "dit.to('get_device()')",
            # Upstream's generation loop, after the clip.
            "dit.to('cpu')",
            'border:vae_decode',
        ],
        runner.events.log,
    )

  def test_stage_borders_enclose_the_stages(self):
    runner = _FakeRunner()
    _restore(runner)
    self.assertEqual(
        [
            'border:begin',
            'vae.preprocess',
            'vae.encode',
            'border:vae_encode',
            'get_condition',
            'inference',
            "vae.to('get_device()')",
            'border:dit',
            'vae_decode',
            'border:vae_decode',
        ],
        runner.events.log,
    )

  def test_every_move_is_timed_with_upstream_offload(self):
    moves: list[float] = []
    runner = _FakeRunner()
    _restore(runner, offload='upstream', move_log=moves)
    self.assertEqual(8, len(moves))
    self.assertTrue(all(duration >= 0.0 for duration in moves))
    # The timing wrappers are gone afterwards.
    self.assertNotIn('to', vars(runner.dit))
    self.assertNotIn('to', vars(runner.vae))

  def test_compute_only_stages_and_syncs_for_none_swap_and_upstream(self):
    def run_timed(offload: str) -> tuple[
        timing_lib.ClipTiming, list[float] | None, list[str]
    ]:
      now = [0.0]
      runner = _FakeRunner()
      real_add = runner.events.add

      def advancing_add(event: str) -> None:
        real_add(event)
        if event == 'vae.encode':
          now[0] += 0.100
        elif event == 'inference':
          now[0] += 0.250
        elif event == 'vae_decode':
          now[0] += 0.150
        elif event.startswith('dit.to('):
          now[0] += 0.400
        elif event.startswith('vae.to(') and offload == 'upstream':
          now[0] += 0.050

      moves: list[float] | None = [] if offload != 'none' else None
      recorder = timing_lib.StageRecorder(
          clock=lambda: now[0],
          sync=lambda: real_add('sync'),
          on_border=lambda border: real_add(f'border:{border}'),
      )
      clip = torch.zeros(1, 3, 5, 16, 16)
      with mock.patch.object(runner.events, 'add', advancing_add):
        bench.restore_clip(
            runner,
            clip,
            torch.zeros(16, 2, 2, 2),
            None,
            torch.ones(2, 4),
            torch.zeros(2, 4),
            device=torch.device('cpu'),
            recorder=recorder,
            offload=offload,
            vae_posterior='mode',
            move_log=moves,
        )
      return recorder.end(), moves, runner.events.log

    # none: stage sum = wall, no offload.
    none_timing, none_moves, none_log = run_timed('none')
    self.assertIsNone(none_moves)
    self.assertAlmostEqual(100.0, none_timing.vae_encode_ms, places=6)
    self.assertAlmostEqual(250.0, none_timing.dit_ms, places=6)
    self.assertAlmostEqual(150.0, none_timing.vae_decode_ms, places=6)
    self.assertAlmostEqual(500.0, none_timing.total_ms, places=6)
    self.assertAlmostEqual(500.0, none_timing.wall_ms, places=6)
    self.assertEqual(4, none_log.count('sync'))

    # swap: exactly two DiT moves (device, cpu), VAE never moved by driver,
    # one sync before and after every move, stage times equal compute times.
    swap_timing, swap_moves, swap_log = run_timed('swap')
    assert swap_moves is not None
    self.assertEqual(2, len(swap_moves))
    self.assertAlmostEqual(800.0, sum(swap_moves) * 1000.0, places=6)
    self.assertAlmostEqual(100.0, swap_timing.vae_encode_ms, places=6)
    self.assertAlmostEqual(250.0, swap_timing.dit_ms, places=6)
    self.assertAlmostEqual(150.0, swap_timing.vae_decode_ms, places=6)
    self.assertAlmostEqual(500.0, swap_timing.total_ms, places=6)
    self.assertAlmostEqual(1300.0, swap_timing.wall_ms, places=6)
    self.assertEqual(
        [
            'sync',
            'border:begin',
            'vae.preprocess',
            'vae.encode',
            'sync',
            'border:vae_encode',
            'sync',
            "dit.to(device(type='cpu'))",
            'sync',
            'get_condition',
            'inference',
            "vae.to('get_device()')",
            'sync',
            "dit.to('cpu')",
            'sync',
            'sync',
            'border:dit',
            'vae_decode',
            'sync',
            'border:vae_decode',
        ],
        swap_log,
    )

    # upstream: M11 order unchanged, sync before & after every move, stage
    # times equal pure compute times, wall = total + offload.
    up_timing, up_moves, up_log = run_timed('upstream')
    assert up_moves is not None
    self.assertEqual(8, len(up_moves))
    # 5 dit moves (5*400) + 3 vae moves (3*50) = 2150 ms.
    self.assertAlmostEqual(2150.0, sum(up_moves) * 1000.0, places=6)
    self.assertAlmostEqual(100.0, up_timing.vae_encode_ms, places=6)
    self.assertAlmostEqual(250.0, up_timing.dit_ms, places=6)
    self.assertAlmostEqual(150.0, up_timing.vae_decode_ms, places=6)
    self.assertAlmostEqual(500.0, up_timing.total_ms, places=6)
    self.assertAlmostEqual(2650.0, up_timing.wall_ms, places=6)
    # Every .to() call is immediately bracketed by sync before and after.
    for index, event in enumerate(up_log):
      if '.to(' in event:
        self.assertEqual('sync', up_log[index - 1], (index, up_log))
        self.assertEqual('sync', up_log[index + 1], (index, up_log))

  def test_decode_hook_is_removed_after_success(self):
    runner = _FakeRunner()
    _restore(runner)
    self.assertNotIn('vae_decode', vars(runner))
    self.assertEqual(
        _FakeRunner.vae_decode, type(runner).__dict__['vae_decode']
    )
    # A second clip with the same runner marks its own borders.
    _restore(runner)
    self.assertEqual(2, runner.events.log.count('border:dit'))

  def test_decode_hook_is_removed_after_an_exception(self):
    moves: list[float] = []
    runner = _FakeRunner(fail=True)
    with self.assertRaisesRegex(RuntimeError, 'out of memory'):
      _restore(runner, offload='upstream', move_log=moves)
    self.assertNotIn('vae_decode', vars(runner))
    self.assertNotIn('to', vars(runner.dit))
    self.assertNotIn('to', vars(runner.vae))
    self.assertFalse(torch.is_autocast_enabled('cpu'))
    self.assertTrue(torch.is_grad_enabled())

  def test_an_attribute_named_vae_decode_on_the_instance_is_put_back(self):
    runner = _FakeRunner()
    own = runner.vae_decode
    runner.vae_decode = own
    _restore(runner)
    self.assertIs(own, vars(runner)['vae_decode'])

  def test_an_attribute_named_to_on_a_module_instance_is_put_back(self):
    for fail in (False, True):
      with self.subTest(fail=fail):
        moves: list[float] = []
        runner = _FakeRunner(fail=fail)
        own = runner.dit.to
        runner.dit.to = own
        if fail:
          with self.assertRaisesRegex(RuntimeError, 'out of memory'):
            _restore(runner, offload='upstream', move_log=moves)
        else:
          _restore(runner, offload='upstream', move_log=moves)
        self.assertIs(own, vars(runner.dit)['to'])
        self.assertNotIn('to', vars(runner.vae))

  def test_output_is_frames_first(self):
    sample, _ = _restore(_FakeRunner())
    self.assertEqual((5, 3, 16, 16), tuple(sample.shape))
    self.assertEqual([0.0, 1.0, 2.0, 3.0, 4.0], sample[:, 0, 0, 0].tolist())

  def test_padded_frames_are_encoded_and_trimmed_again(self):
    for frames, padded in ((2, 5), (4, 5), (6, 9), (10, 13)):
      with self.subTest(frames=frames):
        runner = _FakeRunner()
        sample, _ = _restore(runner, frames=frames)
        encoded = runner.vae.encoded[0]
        self.assertEqual((1, 3, padded, 16, 16), encoded['shape'])
        # The padding repeats the last frame.
        self.assertEqual(float(frames - 1), encoded['last_frame'])
        self.assertEqual((frames, 3, 16, 16), tuple(sample.shape))
        self.assertEqual(
            [float(t) for t in range(frames)], sample[:, 0, 0, 0].tolist()
        )

  def test_single_frame(self):
    runner = _FakeRunner()
    sample, _ = _restore(runner, frames=1)
    self.assertEqual((1, 3, 1, 16, 16), runner.vae.encoded[0]['shape'])
    self.assertEqual((1, 3, 16, 16), tuple(sample.shape))


class ToUint8FramesTest(unittest.TestCase):

  def test_equals_the_upstream_expression_on_half_way_values(self):
    # (x * 0.5 + 0.5) * 255 lands on k + 0.5 for these values.
    levels = torch.tensor([0.5, 1.5, 2.5, 126.5, 127.5, 128.5, 253.5, 254.5])
    values = torch.cat([
        levels / 127.5 - 1.0,
        torch.tensor([-3.0, -1.0, 0.0, 1.0, 2.5, 0.2, -0.7, 0.999]),
    ])
    for dtype in (torch.float32, torch.bfloat16):
      with self.subTest(dtype=dtype):
        sample = values.to(dtype).reshape(2, 1, 2, 4).repeat(1, 3, 1, 1)
        original = sample.clone()
        frames = bench.to_uint8_frames(sample)
        self.assertEqual(np.uint8, frames.dtype)
        self.assertEqual((2, 2, 4, 3), frames.shape)
        # Upstream: t c h w -> t h w c, then this expression, then uint8.
        upstream = original.permute(0, 2, 3, 1)
        upstream = upstream.clip(-1, 1).mul_(0.5).add_(0.5).mul_(255).round()
        self.assertTrue(
            np.array_equal(upstream.to(torch.uint8).numpy(), frames)
        )
        # The input tensor is left as it was.
        self.assertTrue(torch.equal(original, sample))

  def test_known_values(self):
    sample = (
        torch.tensor([-3.0, -1.0, 0.0, 1.0, 2.5, 0.2])
        .reshape(1, 1, 1, 6)
        .repeat(1, 3, 1, 1)
    )
    frames = bench.to_uint8_frames(sample)
    # 0.0 maps to 127.5, which rounds half to even: 128.
    self.assertEqual([0, 0, 128, 255, 255, 153], frames[0, 0, :, 0].tolist())
    self.assertTrue(np.array_equal(frames[..., 0], frames[..., 2]))


class _FakeBackend:
  """A backend with scripted stage times and outputs made from the input."""

  def __init__(self, args: Any, plan: bench.Plan, **options: Any):
    self.args = args
    self.plan = plan
    self.options = options
    self.requests: list[protocol.ClipRequest] = []
    self.closed = False

  def init(self) -> dict[str, Any]:
    if self.options.get('init_error'):
      raise RuntimeError('cannot load the checkpoint (fake)')
    return {
        'init': {'import_ms': 10.0, 'load_ms': 20.0, 'compile_ms': 0.0},
        'settings': {
            'attention_kernel': 'torch-sdpa (shim)',
            'norm_kernel': 'torch (shim)',
        },
        'deviations': ['D7'],
    }

  def generate(self, request: protocol.ClipRequest) -> bench.ClipOutput:
    self.requests.append(request)
    if self.options.get('generate_error') == request.index:
      raise RuntimeError('CUDA error (fake)')
    frames = np.load(self.plan.input_plan.input_u8) + np.uint8(request.index)
    if self.options.get('flat') == request.index:
      frames = np.full_like(frames, 128)
    if self.options.get('wrong_shape') == request.index:
      frames = frames[:, :, :-1]
    if 'levels' in self.options:
      # Half of the values at each of two levels.
      frames = np.empty_like(frames)
      frames[..., 0::2, :] = self.options['levels'][0]
      frames[..., 1::2, :] = self.options['levels'][1]
    offload_ms = (
        12.0 if self.args.offload != bench.OFFLOAD_NONE else None
    )
    wall_ms = 300.0 + (offload_ms or 0.0)
    clip_timing = timing_lib.ClipTiming(
        100.0, 150.0, 50.0, 300.0, wall_ms=wall_ms
    )
    if self.options.get('nan_timing') == request.index:
      clip_timing = timing_lib.ClipTiming(
          float('nan'), 150.0, 50.0, 300.0, wall_ms=wall_ms
      )
    return bench.ClipOutput(
        timing=clip_timing,
        frames=frames,
        finite=self.options.get('not_finite') != request.index,
        postprocess_ms=1.5,
        offload_ms=offload_ms,
        stage_peaks_mib=self.options.get('stage_peaks'),
    )

  def memory_stats(self) -> dict[str, Any]:
    return dict(self.options.get('memory_stats', {}))

  def close(self) -> None:
    self.closed = True


class BenchTestCase(unittest.TestCase):

  def setUp(self):
    super().setUp()
    temporary = tempfile.TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    self.tmp = temporary.name
    self.inputs_dir = os.path.join(self.tmp, 'inputs dir')
    testing.write_inputs(self.inputs_dir)
    self.seedvr_dir = os.path.join(self.tmp, 'upstream')
    pinned = {}
    for relative in bench.UPSTREAM_FILES_SHA256:
      path = os.path.join(self.seedvr_dir, *relative.split('/'))
      self._touch(path, f'content of {relative}\n')
      pinned[relative] = protocol.sha256_file(path)
    self.enterContext(mock.patch.object(bench, 'UPSTREAM_FILES_SHA256', pinned))
    self.dit_checkpoint = os.path.join(self.tmp, 'ckpts', 'dit.pth')
    self.vae_checkpoint = os.path.join(self.tmp, 'ckpts', 'vae.pth')
    self._touch(self.dit_checkpoint)
    self._touch(self.vae_checkpoint)
    self.out_dir = os.path.join(self.tmp, 'runs', 'run a')
    self.backends: list[_FakeBackend] = []
    # The driver changes the root logger, and the real backend the working
    # directory, the environment and the import state of the process.
    self.enterContext(mock.patch.dict(os.environ))
    self.enterContext(mock.patch.dict(sys.modules))
    self.enterContext(mock.patch.object(sys, 'path', list(sys.path)))
    self.addCleanup(os.chdir, os.getcwd())
    root = logging.getLogger()
    self.addCleanup(self._restore_logging, list(root.handlers), root.level)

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

  def argv(self, *extra: str) -> list[str]:
    flags = []
    for element in testing.program_argv('fake_nvidia_smi'):
      flags += ['--nvidia_smi_cmd', element]
    return [
        '--seedvr_dir', self.seedvr_dir,
        '--dit_checkpoint', self.dit_checkpoint,
        '--vae_checkpoint', self.vae_checkpoint,
        '--inputs_dir', self.inputs_dir,
        '--out_dir', self.out_dir,
        '--env_name', 'test',
        '--vram_interval_ms', '20',
        *flags,
        *extra,
    ]  # pyformat: disable

  def factory(self, **options: Any):
    def make(args: Any, plan: bench.Plan) -> _FakeBackend:
      backend = _FakeBackend(args, plan, **options)
      self.backends.append(backend)
      return backend

    return make

  def run_main(
      self, argv: list[str], backend_factory: Any = None, **options: Any
  ) -> tuple[int, str, str]:
    """Runs the driver in this process; returns status, stdout, stderr."""
    if backend_factory is None:
      backend_factory = self.factory(**options)
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
      status = bench.main(argv, backend_factory=backend_factory)
    return status, stdout.getvalue(), stderr.getvalue()

  def result(self, out_dir: str | None = None) -> dict[str, Any]:
    path = os.path.join(out_dir or self.out_dir, 'result.json')
    with open(path, encoding='utf-8') as f:
      return json.load(f)

  def assert_valid(self, result: dict[str, Any]) -> None:
    self.assertEqual([], result_lib.validate(result))


class RunTest(BenchTestCase):

  def test_formal_run_with_the_fake_backend(self):
    status, _, stderr = self.run_main(self.argv())
    self.assertEqual(0, status, stderr)
    result = result_lib.load_result(os.path.join(self.out_dir, 'result.json'))
    self.assert_valid(result)
    self.assertEqual('ok', result['status'])
    self.assertIsNone(result['error'])
    self.assertEqual(_CONFIG_ID, result['run']['config_id'])
    self.assertEqual('bench_seedvr2_torch.py', result['run']['script'])
    config = result['config']
    self.assertEqual(
        ('torch', 'eager', None, 'seedvr2-3b', 't5_32x32'),
        (
            config['backend'],
            config['mode'],
            config['variant'],
            config['model'],
            config['profile'],
        ),
    )
    self.assertEqual(
        (5, 32, 32, 16, 16, 1, 1.0, 1, 2, 5, 'none'),
        (
            config['frames'],
            config['height'],
            config['width'],
            config['lr_height'],
            config['lr_width'],
            config['steps'],
            config['cfg_scale'],
            config['batch'],
            config['num_warmup'],
            config['num_timed'],
            config['cache_state'],
        ),
    )
    self.assertEqual(
        {
            'vae_encoder': 'bf16',
            'dit': 'bf16 weights, fp32 RoPE, bf16 autocast',
            'vae_decoder': 'bf16',
        },
        config['precision'],
    )
    self.assertEqual(
        dict.fromkeys(('vae_encoder', 'dit', 'vae_decoder'), 'pytorch-eager'),
        config['accelerator'],
    )
    self.assertEqual(
        {
            'offload': 'none',
            'vae_posterior': 'mode',
            'dit_weights': 'bf16',
            'color_fix': 'off',
            'rope_table': 'bounded',
            'kernels': 'auto',
            # Known after the backend started.
            'attention_kernel': 'torch-sdpa (shim)',
            'norm_kernel': 'torch (shim)',
        },
        config['settings'],
    )
    self.assertEqual(
        ['D1', 'D2', 'D3', 'D4', 'D5', 'D6', 'D7', 'D8'], config['deviations']
    )
    self.assertEqual(7, len(result['clips']))
    self.assertEqual(
        ['warmup'] * 2 + ['timed'] * 5, [c['kind'] for c in result['clips']]
    )
    self.assertEqual(
        list(range(7)), [r.index for r in self.backends[0].requests]
    )
    summary = result['summary']
    self.assertTrue(summary['formal'], summary['violations'])
    self.assertEqual(5, summary['n_timed'])
    self.assertEqual(300.0, summary['e2e_ms']['median'])
    self.assertEqual(100.0, summary['vae_encode_ms']['median'])
    self.assertEqual(150.0, summary['dit_ms']['median'])
    self.assertEqual(50.0, summary['vae_decode_ms']['median'])
    self.assertEqual([], result['warnings'])
    init = result['init']
    self.assertEqual(
        (10.0, 20.0, 0.0),
        (init['import_ms'], init['load_ms'], init['compile_ms']),
    )
    self.assertGreaterEqual(init['total_ms'], 0.0)
    self.assertGreaterEqual(init['other_ms'], 0.0)
    self.assertEqual(
        {
            'dir': self.seedvr_dir,
            'commit': bench.UPSTREAM_COMMIT,
            'pinned': True,
            'files': dict(bench.UPSTREAM_FILES_SHA256),
        },
        result['software']['upstream'],
    )
    self.assertEqual(
        protocol.verify_inputs(self.inputs_dir)['content_id'],
        result['inputs']['content_id'],
    )
    self.assertTrue(self.backends[0].closed)
    self.assertTrue(os.path.isfile(os.path.join(self.out_dir, 'run.log')))
    self.assertTrue(
        os.path.isfile(os.path.join(self.out_dir, 'vram_samples.csv'))
    )

  def test_clip_records_and_output_files(self):
    status, _, _ = self.run_main(
        self.argv(),
        stage_peaks={'vae_encode': 1.0, 'dit': 9.5, 'vae_decode': 3.0},
    )
    self.assertEqual(0, status)
    result = self.result()
    self.assert_valid(result)
    input_u8 = np.load(os.path.join(self.inputs_dir, 'input_u8.npy'))
    for index, clip in enumerate(result['clips']):
      with self.subTest(index=index):
        self.assertEqual(
            (index, index, index),
            (clip['index'], clip['seed'], clip['noise_slice']),
        )
        self.assertEqual(
            (100.0, 150.0, 50.0, 300.0),
            (
                clip['vae_encode_ms'],
                clip['dit_ms'],
                clip['vae_decode_ms'],
                clip['total_ms'],
            ),
        )
        self.assertEqual(
            clip['total_ms'],
            clip['vae_encode_ms'] + clip['dit_ms'] + clip['vae_decode_ms'],
        )
        self.assertIsNone(clip['offload_ms'])
        self.assertEqual(1.5, clip['postprocess_ms'])
        self.assertGreaterEqual(clip['write_ms'], 0.0)
        self.assertEqual(f'outputs/clip_{index:03d}.npy', clip['output'])
        path = os.path.join(self.out_dir, clip['output'])
        self.assertEqual(protocol.sha256_file(path), clip['output_sha256'])
        protocol.check_npy_file(path, '|u1', (5, 32, 32, 3))
        frames = np.load(path)
        self.assertTrue(np.array_equal(input_u8 + np.uint8(index), frames))
        stats = clip['pixel_stats']
        self.assertAlmostEqual(float(frames.mean()), stats['mean'])
        self.assertAlmostEqual(float(frames.std()), stats['std'])
        self.assertEqual(
            (int(frames.min()), int(frames.max()), True),
            (stats['min'], stats['max'], stats['finite']),
        )
        self.assertEqual(protocol.u8_pixel_stats(path)['mean'], stats['mean'])
        self.assertFalse(clip['degenerate'])
        self.assertEqual(
            {'vae_encode': 1.0, 'dit': 9.5, 'vae_decode': 3.0},
            clip['torch_stage_peaks_mib'],
        )
        self.assertEqual({}, clip['extra'])
    self.assertCountEqual(
        [f'clip_{index:03d}.npy' for index in range(7)],
        os.listdir(os.path.join(self.out_dir, 'outputs')),
    )

  def test_memory_statistics_of_the_backend_reach_the_vram_section(self):
    stats = {
        'torch_max_memory_allocated_mib': 14000.5,
        'torch_max_memory_reserved_mib': 15000.0,
        'torch_stage_peaks_mib': {
            'vae_encode': 13000.0,
            'dit': 14000.5,
            'vae_decode': 13500.0,
        },
    }
    status, _, _ = self.run_main(self.argv(), memory_stats=stats)
    self.assertEqual(0, status)
    result = self.result()
    self.assert_valid(result)
    for key, value in stats.items():
      self.assertEqual(value, result['vram'][key])

  def test_write_png_adds_the_frames_of_every_clip(self):
    status, _, _ = self.run_main(
        self.argv('--write_png', '--num_warmup', '0', '--num_timed', '1')
    )
    self.assertEqual(0, status)

    directory = os.path.join(self.out_dir, 'outputs', 'clip_000')
    self.assertEqual(
        [f'frame_{t:04d}.png' for t in range(5)], sorted(os.listdir(directory))
    )
    frames = np.load(os.path.join(self.out_dir, 'outputs', 'clip_000.npy'))
    with Image.open(os.path.join(directory, 'frame_0003.png')) as png:
      self.assertTrue(np.array_equal(frames[3], np.asarray(png)))

  def test_offload_modes_record_offload_and_wall_without_violation(self):
    for offload, variant in (('swap', 'swap'), ('upstream', 'offload')):
      with self.subTest(offload=offload):
        self.out_dir = os.path.join(self.tmp, 'runs', f'run_{offload}')
        status, _, _ = self.run_main(
            self.argv('--offload', offload, '--variant', variant)
        )
        self.assertEqual(0, status)
        result = self.result()
        self.assert_valid(result)
        self.assertEqual([], result['summary']['violations'])
        self.assertTrue(result['summary']['formal'])
        self.assertEqual(offload, result['config']['settings']['offload'])
        # Residency is not 'none': D3 is not in effect.
        self.assertEqual(
            ['D1', 'D2', 'D4', 'D5', 'D6', 'D7', 'D8'],
            result['config']['deviations'],
        )
        self.assertEqual(
            [12.0] * 7, [c['offload_ms'] for c in result['clips']]
        )
        self.assertEqual(
            [312.0] * 7, [c['wall_ms'] for c in result['clips']]
        )
        self.assertEqual(12.0, result['summary']['offload_ms']['median'])
        self.assertEqual(312.0, result['summary']['wall_ms']['median'])

  def test_fp32_transformer_weights_record_precision_without_violation(self):
    status, _, _ = self.run_main(
        self.argv('--dit_weights', 'fp32', '--variant', 'fp32w')
    )
    self.assertEqual(0, status)
    result = self.result()
    self.assert_valid(result)
    self.assertTrue(result['summary']['formal'])
    self.assertEqual([], result['summary']['violations'])
    self.assertEqual(
        'fp32 weights, bf16 autocast', result['config']['precision']['dit']
    )
    self.assertNotIn('D6', result['config']['deviations'])
    self.assertEqual(
        'torch-eager-fp32w-seedvr2-3b-t5_32x32-test-none',
        result['run']['config_id'],
    )

  def test_colour_fix_is_not_formal(self):
    self._touch(
        os.path.join(
            self.seedvr_dir, 'projects', 'video_diffusion_sr', 'color_fix.py'
        )
    )
    status, _, _ = self.run_main(
        self.argv('--color_fix', 'wavelet', '--variant', 'wavelet')
    )
    self.assertEqual(0, status)
    result = self.result()
    self.assert_valid(result)
    self.assertEqual(['COLOR_FIX_ON'], result['summary']['violations'])

  def test_too_few_clips_are_not_formal(self):
    status, _, _ = self.run_main(
        self.argv('--num_warmup', '1', '--num_timed', '4')
    )
    self.assertEqual(0, status)
    result = self.result()
    self.assert_valid(result)
    self.assertEqual(
        ['NUM_WARMUP_LT_2', 'NUM_TIMED_LT_5'], result['summary']['violations']
    )
    self.assertEqual(5, len(result['clips']))
    self.assertEqual(4, result['summary']['n_timed'])

  def test_other_step_count_is_not_formal(self):
    status, _, _ = self.run_main(self.argv('--steps', '2'))
    self.assertEqual(0, status)
    result = self.result()
    self.assert_valid(result)
    self.assertEqual(['STEPS_NOT_1'], result['summary']['violations'])

  def test_compile_mode_names_its_accelerator(self):
    status, _, _ = self.run_main(self.argv('--mode', 'compile'))
    self.assertEqual(0, status)
    result = self.result()
    self.assertEqual('torch.compile', result['config']['accelerator']['dit'])
    self.assertEqual(
        'torch-compile-seedvr2-3b-t5_32x32-test-none',
        result['run']['config_id'],
    )

  def test_degenerate_output_fails_while_generating(self):
    status, _, _ = self.run_main(self.argv(), flat=3)
    self.assertEqual(5, status)
    result = self.result()
    self.assert_valid(result)
    self.assertEqual('failed', result['status'])
    self.assertEqual('generate', result['error']['phase'])
    self.assertEqual('DegenerateOutputError', result['error']['type'])
    self.assertIn('clip 3 is degenerate', result['error']['message'])
    self.assertEqual(4, len(result['clips']))
    self.assertTrue(result['clips'][3]['degenerate'])
    self.assertIn('DEGENERATE_OUTPUT', result['summary']['violations'])
    self.assertTrue(self.backends[0].closed)

  def test_clip_at_the_degenerate_threshold_is_accepted(self):
    # Half 126 and half 130: standard deviation exactly 2.0.
    status, _, _ = self.run_main(self.argv(), levels=(126, 130))
    self.assertEqual(0, status)
    result = self.result()
    self.assert_valid(result)
    self.assertEqual(2.0, result['clips'][0]['pixel_stats']['std'])
    self.assertFalse(result['clips'][0]['degenerate'])

  def test_clip_just_below_the_degenerate_threshold_fails(self):
    # Half 127 and half 130: standard deviation 1.5.
    status, _, _ = self.run_main(self.argv(), levels=(127, 130))
    self.assertEqual(5, status)
    result = self.result()
    self.assert_valid(result)
    self.assertEqual(1.5, result['clips'][0]['pixel_stats']['std'])
    self.assertTrue(result['clips'][0]['degenerate'])
    self.assertIn('std=1.500', result['error']['message'])

  def test_stage_time_that_is_not_a_number_still_leaves_a_result(self):
    status, _, _ = self.run_main(self.argv(), nan_timing=1)
    self.assertEqual(1, status)
    result = self.result()
    self.assertEqual('failed', result['status'])
    self.assertEqual('InvalidResult', result['error']['type'])
    self.assertIn('/clips/1/vae_encode_ms', result['error']['message'])
    self.assertIsNone(result['clips'][1]['vae_encode_ms'])
    self.assertEqual(7, len(result['clips']))

  def test_output_that_is_not_finite_fails_while_generating(self):
    status, _, _ = self.run_main(self.argv(), not_finite=0)
    self.assertEqual(5, status)
    result = self.result()
    self.assert_valid(result)
    self.assertIn('finite=False', result['error']['message'])
    self.assertFalse(result['clips'][0]['pixel_stats']['finite'])

  def test_backend_error_while_generating(self):
    status, _, _ = self.run_main(self.argv(), generate_error=2)
    self.assertEqual(5, status)
    result = self.result()
    self.assert_valid(result)
    self.assertEqual(
        ('generate', 'RuntimeError'),
        (result['error']['phase'], result['error']['type']),
    )
    self.assertEqual(2, len(result['clips']))

  def test_output_of_the_wrong_shape_fails_while_generating(self):
    status, _, _ = self.run_main(self.argv(), wrong_shape=1)
    self.assertEqual(5, status)
    result = self.result()
    self.assert_valid(result)
    self.assertIn('expected uint8 [5, 32, 32, 3]', result['error']['message'])
    self.assertEqual(1, len(result['clips']))

  def test_backend_init_error(self):
    status, _, _ = self.run_main(self.argv(), init_error=True)
    self.assertEqual(4, status)
    result = self.result()
    self.assert_valid(result)
    self.assertEqual('failed', result['status'])
    self.assertEqual('init', result['error']['phase'])
    self.assertIn('cannot load the checkpoint', result['error']['message'])
    self.assertEqual([], result['clips'])
    self.assertTrue(self.backends[0].closed)

  def test_rerun_of_a_complete_run_does_nothing(self):
    self.assertEqual(0, self.run_main(self.argv())[0])
    before = protocol.sha256_file(os.path.join(self.out_dir, 'result.json'))
    status, stdout, _ = self.run_main(self.argv())
    self.assertEqual(0, status)
    self.assertEqual(f'ALREADY_COMPLETE {self.out_dir}\n', stdout)
    self.assertEqual(1, len(self.backends))
    self.assertEqual(
        before, protocol.sha256_file(os.path.join(self.out_dir, 'result.json'))
    )

  def test_other_configuration_in_the_same_directory_is_refused(self):
    self.assertEqual(0, self.run_main(self.argv())[0])
    status, _, stderr = self.run_main(
        self.argv('--vae_posterior', 'sample', '--variant', 'sample')
    )
    self.assertEqual(3, status)
    self.assertIn('preflight failed', stderr)
    self.assertEqual(1, len(self.backends))
    status, _, _ = self.run_main(
        self.argv('--vae_posterior', 'sample', '--variant', 'sample', '--force')
    )
    self.assertEqual(0, status)
    self.assertEqual(
        'sample', self.result()['config']['settings']['vae_posterior']
    )

  def test_failed_attempt_is_kept_and_the_run_can_be_repeated(self):
    self.assertEqual(5, self.run_main(self.argv(), generate_error=0)[0])
    status, _, _ = self.run_main(self.argv())
    self.assertEqual(0, status)
    result = self.result()
    self.assert_valid(result)
    self.assertEqual(2, result['run']['attempt'])
    attempt = os.path.join(self.out_dir, 'attempts', 'attempt_001')
    self.assertEqual('failed', self.result(attempt)['status'])


class PreflightTest(BenchTestCase):

  def assert_preflight(self, argv: list[str], *messages: str) -> None:
    status, stdout, stderr = self.run_main(argv)
    self.assertEqual(3, status)
    self.assertEqual('', stdout)
    self.assertIn('bench_seedvr2_torch: preflight failed:', stderr)
    for message in messages:
      self.assertIn(message, stderr)
    self.assertEqual([], self.backends)
    self.assertFalse(os.path.exists(self.out_dir))

  def test_missing_checkpoints(self):
    os.remove(self.dit_checkpoint)
    self.assert_preflight(
        self.argv(), '--dit_checkpoint', 'dit.pth: not a file'
    )
    self._touch(self.dit_checkpoint)
    os.remove(self.vae_checkpoint)
    self.assert_preflight(
        self.argv(), '--vae_checkpoint', 'vae.pth: not a file'
    )

  def test_tampered_input(self):
    path = os.path.join(self.inputs_dir, 'dit_noise_f32.npy')
    with open(path, 'r+b') as f:
      f.seek(-5, os.SEEK_END)
      byte = f.read(1)
      f.seek(-1, os.SEEK_CUR)
      f.write(bytes([byte[0] ^ 0x10]))
    self.assert_preflight(self.argv(), 'dit_noise_f32.npy: sha256')

  def test_missing_inputs_directory(self):
    argv = self.argv()
    argv[argv.index('--inputs_dir') + 1] = os.path.join(self.tmp, 'absent')
    self.assert_preflight(argv, 'inputs directory not found')

  def test_schedule_longer_than_the_noise_files(self):
    self.assert_preflight(
        self.argv('--num_warmup', '2', '--num_timed', '7'), '9', '8'
    )

  def test_changed_upstream_file(self):
    path = os.path.join(self.seedvr_dir, 'configs_3b', 'main.yaml')
    self._touch(path, 'sampling:\n  steps: 2\n')
    self.assert_preflight(
        self.argv(),
        'configs_3b/main.yaml: sha256',
        'differs from the pinned',
        '--allow_unpinned_upstream',
    )

  def test_missing_upstream_file(self):
    os.remove(os.path.join(self.seedvr_dir, 'pos_emb.pt'))
    self.assert_preflight(
        self.argv(), 'pos_emb.pt: missing from the upstream checkout'
    )

  def test_missing_upstream_directory(self):
    argv = self.argv()
    argv[argv.index('--seedvr_dir') + 1] = os.path.join(self.tmp, 'empty')
    self.assert_preflight(
        argv, 'infer.py: missing from the upstream checkout', '9 of 9'
    )

  def test_unpinned_upstream_can_be_allowed(self):
    self._touch(
        os.path.join(self.seedvr_dir, 'models', 'dit_v2', 'nadit.py'), 'new\n'
    )
    os.remove(os.path.join(self.seedvr_dir, 'neg_emb.pt'))
    status, _, stderr = self.run_main(self.argv('--allow_unpinned_upstream'))
    self.assertEqual(0, status, stderr)
    result = self.result()
    self.assert_valid(result)
    self.assertEqual(['UPSTREAM_UNPINNED'], result['warnings'])
    upstream = result['software']['upstream']
    self.assertFalse(upstream['pinned'])
    self.assertIsNone(upstream['files']['neg_emb.pt'])
    self.assertNotEqual(
        bench.UPSTREAM_FILES_SHA256['models/dit_v2/nadit.py'],
        upstream['files']['models/dit_v2/nadit.py'],
    )
    self.assertEqual(
        bench.UPSTREAM_FILES_SHA256['pos_emb.pt'],
        upstream['files']['pos_emb.pt'],
    )

  def test_colour_fix_needs_the_optional_upstream_file(self):
    self.assert_preflight(
        self.argv('--color_fix', 'wavelet', '--variant', 'wavelet'),
        'projects/video_diffusion_sr/color_fix.py',
    )

  def test_nan_in_inputs_manifest_is_a_preflight_failure(self):
    path = os.path.join(self.inputs_dir, protocol.MANIFEST_NAME)
    with open(path, encoding='utf-8') as f:
      text = f.read()
    tampered = text.replace('"content_seed": 0', '"content_seed": NaN')
    self.assertNotEqual(text, tampered)
    with open(path, 'w', encoding='utf-8') as f:
      f.write(tampered)
    for extra in ((), ('--dry_run',)):
      with self.subTest(extra=extra):
        status, _, stderr = self.run_main(self.argv(*extra))
        self.assertEqual(3, status, stderr)
        self.assertIn('not valid JSON', stderr)
        self.assertNotIn('Traceback', stderr)
    self.assertFalse(os.path.exists(self.out_dir))
    self.assertEqual([], self.backends)

  def test_busy_gpu_with_strict_gpu_idle(self):
    os.environ['FAKE_NVIDIA_SMI_UTILIZATION'] = '90'
    with mock.patch.object(bench.vram_lib, 'IDLE_SETTLE_TIMEOUT_S', 0.3):
      status, _, _ = self.run_main(self.argv('--strict_gpu_idle'))
    self.assertEqual(3, status)
    result = self.result()
    self.assert_valid(result)
    self.assertEqual('preflight', result['error']['phase'])
    self.assertIn('--strict_gpu_idle', result['error']['message'])
    self.assertEqual([], self.backends)

  def test_pinned_hashes_are_those_of_the_upstream_commit(self):
    self.assertEqual(
        'e4de8c24441a67e1b7df56abea10645059bb1185', bench.UPSTREAM_COMMIT
    )
    self.assertEqual(9, len(bench.UPSTREAM_FILES_SHA256))
    for digest in bench.UPSTREAM_FILES_SHA256.values():
      self.assertRegex(digest, r'^[0-9a-f]{64}$')


class UsageTest(BenchTestCase):

  def test_usage_errors_exit_2(self):
    for extra in (
        ('--mode', 'trt_fp16'),
        ('--offload', 'cpu'),
        ('--vae_posterior', 'mean'),
        ('--kernels', 'flash'),
        ('--rope_table', 'fixed'),
        ('--offload', 'swap'),
        ('--offload', 'upstream'),
        ('--dit_weights', 'fp32'),
        ('--color_fix', 'wavelet'),
        ('--vae_posterior', 'sample'),
        ('--rope_table', 'upstream'),
        ('--steps', '0'),
        ('--num_timed', '0'),
        ('--num_warmup', '-1'),
        ('--vram_interval_ms', '0'),
        ('--env_name', 'Lab Machine'),
        ('--variant', 'A/B'),
        ('--no_such_flag',),
    ):
      with self.subTest(extra=extra):
        status, _, stderr = self.run_main(self.argv(*extra))
        self.assertEqual(2, status)
        self.assertIn('error:', stderr)
    self.assertFalse(os.path.exists(self.out_dir))
    self.assertEqual([], self.backends)

  def test_required_flags(self):
    for flag in (
        '--seedvr_dir',
        '--dit_checkpoint',
        '--vae_checkpoint',
        '--inputs_dir',
        '--out_dir',
    ):
      with self.subTest(flag=flag):
        argv = self.argv()
        position = argv.index(flag)
        del argv[position : position + 2]
        status, _, stderr = self.run_main(argv)
        self.assertEqual(2, status)
        self.assertIn(flag, stderr)

  def test_non_default_configurations_need_a_variant(self):
    for flag, value in (
        ('--offload', 'swap'),
        ('--offload', 'upstream'),
        ('--dit_weights', 'fp32'),
        ('--color_fix', 'wavelet'),
        ('--vae_posterior', 'sample'),
        ('--rope_table', 'upstream'),
    ):
      for dry_run in (False, True):
        with self.subTest(flag=flag, value=value, dry_run=dry_run):
          extra = (flag, value, '--dry_run') if dry_run else (flag, value)
          status, _, stderr = self.run_main(self.argv(*extra))
          self.assertEqual(2, status)
          self.assertIn('--variant', stderr)
          self.assertIn(f'{flag} {value}', stderr)
    self.assertFalse(os.path.exists(self.out_dir))
    self.assertEqual([], self.backends)

  def test_help_names_every_flag_and_needs_no_torch(self):
    with self._no_heavy_imports():
      status, stdout, _ = self.run_main(['--help'])
    self.assertEqual(0, status)
    for flag in (
        '--seedvr_dir',
        '--dit_checkpoint',
        '--vae_checkpoint',
        '--inputs_dir',
        '--out_dir',
        '--mode',
        '--offload',
        '--vae_posterior',
        '--dit_weights',
        '--color_fix',
        '--rope_table',
        '--kernels',
        '--write_png',
        '--allow_unpinned_upstream',
        '--num_warmup',
        '--num_timed',
        '--steps',
        '--variant',
        '--env_name',
        '--gpu_index',
        '--vram_interval_ms',
        '--nvidia_smi_cmd',
        '--strict_gpu_idle',
        '--force',
        '--dry_run',
        '--no_capture_console',
    ):
      self.assertIn(flag, stdout)

  @contextlib.contextmanager
  def _no_heavy_imports(self):
    with mock.patch.dict(
        sys.modules,
        {'torch': None, 'numpy': None, 'PIL': None, 'PIL.Image': None},
    ):
      yield

  def test_dry_run_prints_the_plan_and_creates_nothing(self):
    with self._no_heavy_imports():
      status, stdout, stderr = self.run_main(self.argv('--dry_run'))
    self.assertEqual((0, ''), (status, stderr))
    plan = json.loads(stdout)
    self.assertEqual(
        ['config', 'config_id', 'inputs', 'schedule', 'upstream', 'warnings'],
        sorted(plan),
    )
    self.assertEqual(_CONFIG_ID, plan['config_id'])
    self.assertEqual(7, len(plan['schedule']))
    self.assertEqual(
        {'index': 1, 'kind': 'warmup', 'seed': 1, 'noise_slice': 1},
        plan['schedule'][1],
    )
    self.assertEqual(
        2, len([c for c in plan['schedule'] if c['kind'] == 'warmup'])
    )
    self.assertTrue(plan['upstream']['pinned'])
    self.assertEqual('mode', plan['config']['settings']['vae_posterior'])
    self.assertEqual('bf16', plan['config']['settings']['dit_weights'])
    self.assertEqual('bounded', plan['config']['settings']['rope_table'])
    self.assertIn('D6', plan['config']['deviations'])
    self.assertIn('D8', plan['config']['deviations'])
    self.assertEqual([], plan['warnings'])
    self.assertEqual(os.path.abspath(self.inputs_dir), plan['inputs']['dir'])
    self.assertEqual([], self.backends)
    self.assertFalse(os.path.exists(self.out_dir))
    self.assertFalse(os.path.exists(os.path.dirname(self.out_dir)))

  def test_dry_run_with_a_bad_input_is_a_preflight_failure(self):
    os.remove(os.path.join(self.inputs_dir, 'input_f32.npy'))
    status, stdout, stderr = self.run_main(self.argv('--dry_run'))
    self.assertEqual((3, ''), (status, stdout))
    self.assertIn('input_f32.npy', stderr)

  def test_dry_run_warns_about_an_allowed_unpinned_upstream(self):
    os.remove(os.path.join(self.seedvr_dir, 'neg_emb.pt'))
    status, stdout, _ = self.run_main(
        self.argv('--dry_run', '--allow_unpinned_upstream')
    )
    self.assertEqual(0, status)
    plan = json.loads(stdout)
    self.assertEqual(['UPSTREAM_UNPINNED'], plan['warnings'])
    self.assertFalse(plan['upstream']['pinned'])


class RealBackendTest(BenchTestCase):
  """The backend that loads upstream, run on the CPU with a stand-in for it."""

  def setUp(self):
    super().setUp()
    for relative, source in _FAKE_UPSTREAM.items():
      self._touch(os.path.join(self.seedvr_dir, *relative.split('/')), source)
    torch.save(
        torch.full((2, 4), 1.5), os.path.join(self.seedvr_dir, 'pos_emb.pt')
    )
    torch.save(
        torch.full((2, 4), -1.5), os.path.join(self.seedvr_dir, 'neg_emb.pt')
    )
    pinned = dict(bench.UPSTREAM_FILES_SHA256)
    for relative in pinned:
      pinned[relative] = protocol.sha256_file(
          os.path.join(self.seedvr_dir, *relative.split('/'))
      )
    self.enterContext(mock.patch.object(bench, 'UPSTREAM_FILES_SHA256', pinned))
    self.omegaconf_calls: list[tuple[Any, bool]] = []
    omegaconf = types.ModuleType('omegaconf')
    setattr(
        omegaconf,
        'OmegaConf',
        types.SimpleNamespace(
            set_readonly=lambda config, flag: self.omegaconf_calls.append(
                (config, flag)
            )
        ),
    )
    sys.modules['omegaconf'] = omegaconf
    for name in ('flash_attn', 'apex', 'apex.normalization'):
      sys.modules.pop(name, None)
    os.environ.pop('MASTER_ADDR', None)
    os.environ['MASTER_PORT'] = 'before'

  def run_real(self, *extra: str) -> tuple[int, dict[str, Any]]:
    status, _, stderr = self.run_main(
        self.argv(*extra), backend_factory=bench.make_backend
    )
    del stderr
    return status, self.result()

  def test_run_with_the_stand_in_upstream(self):
    cwd = os.getcwd()
    path = list(sys.path)
    status, result = self.run_real()
    self.assertEqual(0, status, result['error'])
    self.assert_valid(result)
    self.assertEqual('ok', result['status'])
    settings = result['config']['settings']
    self.assertEqual('torch-sdpa (shim)', settings['attention_kernel'])
    self.assertEqual('torch (shim)', settings['norm_kernel'])
    self.assertEqual(
        ['D1', 'D2', 'D3', 'D4', 'D5', 'D6', 'D7', 'D8'],
        result['config']['deviations'],
    )
    self.assertEqual('bounded', settings['rope_table'])
    rope_mod = sys.modules['models.dit_v2.rope']
    self.assertIsNot(
        bench.bounded_get_freqs, rope_mod.NaMMRotaryEmbedding3d.get_freqs
    )
    # No CUDA: there are no torch memory counters to report.
    self.assertIsNone(result['vram']['torch_max_memory_allocated_mib'])
    self.assertIsNone(result['vram']['torch_stage_peaks_mib'])
    self.assertEqual(7, len(result['clips']))
    for clip in result['clips']:
      self.assertIsNone(clip['offload_ms'])
      self.assertIsNone(clip['torch_stage_peaks_mib'])
      self.assertGreater(clip['pixel_stats']['std'], 10.0)
      self.assertAlmostEqual(
          clip['total_ms'],
          clip['vae_encode_ms'] + clip['dit_ms'] + clip['vae_decode_ms'],
          places=6,
      )
    # Clip i started from noise slice i: the outputs differ.
    self.assertEqual(
        7, len({clip['output_sha256'] for clip in result['clips']})
    )
    init = result['init']
    self.assertGreater(init['import_ms'], 0.0)
    self.assertGreater(init['load_ms'], 0.0)
    self.assertEqual(0.0, init['compile_ms'])

    # How upstream was driven.
    ((config_path, config_cwd),) = sys.modules['common.config'].LOADS
    self.assertEqual(os.path.join('.', 'configs_3b', 'main.yaml'), config_path)
    self.assertTrue(os.path.samefile(self.seedvr_dir, config_cwd))
    init_calls = sys.modules['common.distributed'].CALLS
    self.assertEqual(1, len(init_calls))
    self.assertFalse(init_calls[0]['cudnn_benchmark'])
    self.assertEqual(datetime.timedelta(seconds=3600), init_calls[0]['timeout'])
    self.assertEqual('127.0.0.1', init_calls[0]['MASTER_ADDR'])
    self.assertTrue(init_calls[0]['MASTER_PORT'].isdecimal())
    infer = sys.modules['projects.video_diffusion_sr.infer']
    self.assertIs(bench.flash_attn_varlen_func, infer.KERNELS[0])
    (runner,) = infer.INSTANCES
    self.assertEqual(
        [
            ('dit', 'cpu', self.dit_checkpoint),
            ('dit.to', 'cpu', torch.bfloat16),
            ('vae', self.vae_checkpoint),
            ('diffusion', 1.0, 0.0, 1),
        ],
        runner.calls[:4],
    )
    self.assertEqual(torch.bfloat16, runner.dit.norm.weight.dtype)
    self.assertEqual(torch.float32, runner.dit.rope.freqs.dtype)
    self.assertEqual(7, len(runner.calls[4:]))
    for call in runner.calls[4:]:
      self.assertEqual(('inference', False), call[:2])
      self.assertTrue(bool((call[2] == 1.5).all()))
      self.assertTrue(bool((call[3] == -1.5).all()))
    self.assertEqual((0.5, 0.5), runner.vae.memory_limit)
    self.assertEqual([(runner.config, False)], self.omegaconf_calls)
    self.assertNotIn('vae_decode', vars(runner))

    # What the backend changed in the process is undone.
    self.assertEqual(cwd, os.getcwd())
    self.assertEqual(path, sys.path)
    self.assertNotIn('MASTER_ADDR', os.environ)
    self.assertEqual('before', os.environ['MASTER_PORT'])
    for name in ('flash_attn', 'apex', 'apex.normalization'):
      self.assertNotIn(name, sys.modules)

  def test_clip_i_reads_slice_i_of_both_noise_files(self):
    status, _ = self.run_real()
    self.assertEqual(0, status)
    infer = sys.modules['projects.video_diffusion_sr.infer']
    mode_calls = [c for c in infer.INSTANCES[-1].calls if c[0] == 'inference']
    # Element 0 of slice k of the test inputs is k in the start noise.
    self.assertEqual(
        [testing.noise_value(k, 0) for k in range(7)],
        [call[4] for call in mode_calls],
    )
    self.assertEqual([float(k) for k in range(7)], [c[4] for c in mode_calls])
    self.out_dir = os.path.join(self.tmp, 'runs', 'run b')
    status, _ = self.run_real(
        '--vae_posterior', 'sample', '--variant', 'sample'
    )
    self.assertEqual(0, status)
    sample_calls = [c for c in infer.INSTANCES[-1].calls if c[0] == 'inference']
    # latent = (mean + std * eps) * 0.9152 with std 0.5: the difference to
    # the mode run gives back element 0 of slice k of the VAE noise.
    for k in range(7):
      with self.subTest(k=k):
        eps = (sample_calls[k][5] - mode_calls[k][5]) / (0.5 * _SCALE)
        self.assertAlmostEqual(testing.eps_value(k, 0), eps, places=4)
        self.assertAlmostEqual(-1.0 - k, eps, places=4)

  def test_step_count_reaches_the_upstream_configuration(self):
    status, result = self.run_real(
        '--num_warmup', '0', '--num_timed', '1', '--steps', '2'
    )
    self.assertEqual(0, status, result['error'])
    infer = sys.modules['projects.video_diffusion_sr.infer']
    self.assertIn(('diffusion', 1.0, 0.0, 2), infer.INSTANCES[-1].calls)
    self.assertEqual(2, result['config']['steps'])
    self.assertEqual(
        ['NUM_WARMUP_LT_2', 'NUM_TIMED_LT_5', 'STEPS_NOT_1'],
        result['summary']['violations'],
    )

  def test_colour_fix_runs_upstreams_function_on_the_host(self):
    self._touch(
        os.path.join(
            self.seedvr_dir, 'projects', 'video_diffusion_sr', 'color_fix.py'
        ),
        _FAKE_COLOR_FIX,
    )
    status, result = self.run_real(
        '--num_warmup',
        '0',
        '--num_timed',
        '1',
        '--color_fix',
        'wavelet',
        '--variant',
        'wavelet',
    )
    self.assertEqual(0, status, result['error'])
    self.assert_valid(result)
    self.assertEqual(
        ['NUM_WARMUP_LT_2', 'NUM_TIMED_LT_5', 'COLOR_FIX_ON'],
        result['summary']['violations'],
    )
    color_fix = sys.modules['projects.video_diffusion_sr.color_fix']
    self.assertEqual(
        [{
            # Both as frames first, on the host.
            'sample': ((5, 3, 32, 32), 'cpu'),
            'reference': ((5, 3, 32, 32), 'cpu'),
        }],
        color_fix.CALLS,
    )
    # The stand-in returns half the model input: that is what was written.
    model_input = np.load(os.path.join(self.inputs_dir, 'input_f32.npy'))
    reference = torch.from_numpy(model_input)[0].permute(1, 0, 2, 3) * 0.5
    expected = bench.to_uint8_frames(reference)
    frames = np.load(os.path.join(self.out_dir, 'outputs', 'clip_000.npy'))
    self.assertTrue(np.array_equal(expected, frames))

  def test_compile_mode_wraps_the_transformer(self):
    compiled = []

    def fake_compile(module: Any) -> Any:
      compiled.append(module)
      return module

    with mock.patch.object(torch, 'compile', fake_compile):
      status, result = self.run_real(
          '--num_warmup', '0', '--num_timed', '1', '--mode', 'compile'
      )
    self.assertEqual(0, status, result['error'])
    infer = sys.modules['projects.video_diffusion_sr.infer']
    self.assertEqual([infer.INSTANCES[-1].dit], compiled)
    self.assertEqual('torch.compile', result['config']['accelerator']['dit'])
    self.assertEqual(0.0, result['init']['compile_ms'])

  def test_eager_mode_does_not_compile(self):
    with mock.patch.object(torch, 'compile', autospec=True) as compile_mock:
      status, _ = self.run_real('--num_warmup', '0', '--num_timed', '1')
    self.assertEqual(0, status)
    compile_mock.assert_not_called()

  def test_sample_posterior_uses_the_canonical_vae_noise(self):
    status, mode = self.run_real('--num_warmup', '0', '--num_timed', '1')
    self.assertEqual(0, status)
    self.out_dir = os.path.join(self.tmp, 'runs', 'run b')
    status, sample = self.run_real(
        '--num_warmup',
        '0',
        '--num_timed',
        '1',
        '--vae_posterior',
        'sample',
        '--variant',
        'sample',
    )
    self.assertEqual(0, status)
    self.assert_valid(sample)
    self.assertNotEqual(
        mode['clips'][0]['output_sha256'], sample['clips'][0]['output_sha256']
    )

  def test_upstream_offload_times_the_moves(self):
    status, result = self.run_real(
        '--num_warmup',
        '0',
        '--num_timed',
        '1',
        '--offload',
        'upstream',
        '--variant',
        'offload',
    )
    self.assertEqual(0, status, result['error'])
    self.assert_valid(result)
    self.assertGreaterEqual(result['clips'][0]['offload_ms'], 0.0)
    infer = sys.modules['projects.video_diffusion_sr.infer']
    inference_calls = [
        c for c in infer.INSTANCES[0].calls if c[0] == 'inference'
    ]
    self.assertEqual(('inference', True), inference_calls[0][:2])
    self.assertNotIn('to', vars(infer.INSTANCES[0].dit))
    # With --offload upstream and default bf16, init loads DiT on CPU and does
    # not move it to device before the first clip's encode.
    init_calls = infer.INSTANCES[0].calls[:3]
    self.assertEqual(
        [
            ('dit', 'cpu', self.dit_checkpoint),
            ('vae', self.vae_checkpoint),
            ('diffusion', 1.0, 0.0, 1),
        ],
        init_calls,
    )

  def test_swap_offload_keeps_dit_on_cpu_and_runs_two_moves(self):
    status, result = self.run_real(
        '--num_warmup',
        '0',
        '--num_timed',
        '1',
        '--offload',
        'swap',
        '--variant',
        'swap',
    )
    self.assertEqual(0, status, result['error'])
    self.assert_valid(result)
    clip = result['clips'][0]
    self.assertGreaterEqual(clip['offload_ms'], 0.0)
    self.assertAlmostEqual(
        clip['wall_ms'], clip['total_ms'] + clip['offload_ms'], places=6
    )
    infer = sys.modules['projects.video_diffusion_sr.infer']
    calls = infer.INSTANCES[0].calls
    self.assertEqual(
        [
            ('dit', 'cpu', self.dit_checkpoint),
            ('vae', self.vae_checkpoint),
            ('diffusion', 1.0, 0.0, 1),
        ],
        calls[:3],
    )
    dit_moves = [c for c in calls if c[0] == 'dit.to']
    self.assertEqual(
        [('dit.to', 'cpu', torch.bfloat16), ('dit.to', 'cpu', torch.bfloat16)],
        dit_moves,
    )
    inference_calls = [c for c in calls if c[0] == 'inference']
    self.assertEqual(('inference', False), inference_calls[0][:2])
    self.assertNotIn('to', vars(infer.INSTANCES[0].dit))

  def test_fp32_weights_keep_upstream_cuda_load_and_fp32_parameters(self):
    status, result = self.run_real(
        '--num_warmup',
        '0',
        '--num_timed',
        '1',
        '--dit_weights',
        'fp32',
        '--variant',
        'fp32w',
    )
    self.assertEqual(0, status, result['error'])
    infer = sys.modules['projects.video_diffusion_sr.infer']
    self.assertEqual(
        ('dit', 'cuda', self.dit_checkpoint), infer.INSTANCES[0].calls[0]
    )
    self.assertEqual(torch.float32, infer.INSTANCES[0].dit.norm.weight.dtype)
    self.assertEqual(torch.float32, infer.INSTANCES[0].dit.rope.freqs.dtype)

  def test_rope_table_upstream_omits_d8(self):
    status, result = self.run_real(
        '--num_warmup',
        '0',
        '--num_timed',
        '1',
        '--rope_table',
        'upstream',
        '--variant',
        'raw_rope',
    )
    self.assertEqual(0, status, result['error'])
    self.assertEqual('upstream', result['config']['settings']['rope_table'])
    self.assertNotIn('D8', result['config']['deviations'])

  def test_bounded_rope_self_check_failure_exits_4_and_restores_attribute(self):
    rope_path = os.path.join(self.seedvr_dir, 'models', 'dit_v2', 'rope.py')
    with open(rope_path, encoding='utf-8') as f:
      source = f.read()
    with open(rope_path, 'w', encoding='utf-8') as f:
      f.write(source.replace("freqs_for='lang'", "freqs_for='pixel'"))
    status, result = self.run_real('--num_warmup', '0', '--num_timed', '1')
    self.assertEqual(4, status)
    self.assertEqual('failed', result['status'])
    self.assertEqual('init', result['error']['phase'])
    self.assertIn('freqs_for', result['error']['message'])
    rope_mod = sys.modules['models.dit_v2.rope']
    self.assertIsNot(
        bench.bounded_get_freqs, rope_mod.NaMMRotaryEmbedding3d.get_freqs
    )

  def test_kernels_upstream_without_the_packages_is_an_init_failure(self):
    cwd = os.getcwd()
    status, result = self.run_real('--kernels', 'upstream')
    self.assertEqual(4, status)
    self.assert_valid(result)
    self.assertEqual('init', result['error']['phase'])
    self.assertEqual('ImportError', result['error']['type'])
    self.assertIn('--kernels upstream needs', result['error']['message'])
    self.assertEqual(cwd, os.getcwd())
    self.assertNotIn(self.seedvr_dir, sys.path)
    self.assertEqual('before', os.environ['MASTER_PORT'])

  def test_kernels_shim_is_recorded(self):
    status, result = self.run_real(
        '--num_warmup', '0', '--num_timed', '1', '--kernels', 'shim'
    )
    self.assertEqual(0, status, result['error'])
    self.assertEqual('shim', result['config']['settings']['kernels'])
    self.assertEqual(
        'torch-sdpa (shim)', result['config']['settings']['attention_kernel']
    )


class _FakeCuda:
  """The peak counters of torch.cuda, scripted in bytes."""

  def __init__(self, allocated: list[int], reserved: list[int]):
    self._allocated = list(allocated)
    self._reserved = list(reserved)
    self.events: list[str] = []

  def max_memory_allocated(self, device: Any) -> int:
    self.events.append(f'allocated:{device}')
    return self._allocated.pop(0)

  def max_memory_reserved(self, device: Any) -> int:
    self.events.append(f'reserved:{device}')
    return self._reserved.pop(0)

  def reset_peak_memory_stats(self, device: Any) -> None:
    self.events.append(f'reset:{device}')


class PeakMemoryTest(unittest.TestCase):

  def test_each_border_reads_the_peak_of_its_stage_and_resets(self):
    mib = 1 << 20
    # Two clips: begin, vae_encode, dit, vae_decode each; then the last read.
    cuda = _FakeCuda(
        [m * mib for m in (9000, 100, 300, 200, 50, 120, 280, 260, 40)],
        [m * mib for m in (9500, 400, 400, 400, 400, 400, 420, 400, 400)],
    )
    peaks = bench.PeakMemory(cuda, 'cuda:0')
    clips = []
    for _ in range(2):
      clip: dict[str, float] = {}
      for border in ('begin', 'vae_encode', 'dit', 'vae_decode'):
        peaks.on_border(border, clip)
      clips.append(clip)
    self.assertEqual(
        [
            {'vae_encode': 100.0, 'dit': 300.0, 'vae_decode': 200.0},
            {'vae_encode': 120.0, 'dit': 280.0, 'vae_decode': 260.0},
        ],
        clips,
    )
    # One read of both counters, then one reset, at each of the 8 borders.
    self.assertEqual(
        ['allocated:cuda:0', 'reserved:cuda:0', 'reset:cuda:0'] * 8, cuda.events
    )
    self.assertEqual(
        {
            # The largest reading of the run: the model load before clip 0.
            'torch_max_memory_allocated_mib': 9000.0,
            'torch_max_memory_reserved_mib': 9500.0,
            # Per stage, the larger of the two clips.
            'torch_stage_peaks_mib': {
                'vae_encode': 120.0,
                'dit': 300.0,
                'vae_decode': 260.0,
            },
        },
        peaks.stats(),
    )
    # stats() read the counters once more and did not reset them.
    self.assertEqual(['allocated:cuda:0', 'reserved:cuda:0'], cuda.events[-2:])
    self.assertEqual(26, len(cuda.events))

  def test_reading_after_the_last_clip_counts_towards_the_run(self):
    mib = 1 << 20
    cuda = _FakeCuda([100 * mib, 700 * mib], [200 * mib, 800 * mib])
    peaks = bench.PeakMemory(cuda, 'cuda:0')
    peaks.on_border('begin', {})
    stats = peaks.stats()
    self.assertEqual(700.0, stats['torch_max_memory_allocated_mib'])
    self.assertEqual(800.0, stats['torch_max_memory_reserved_mib'])
    self.assertIsNone(stats['torch_stage_peaks_mib'])

  def test_without_cuda_nothing_is_recorded(self):
    peaks = bench.PeakMemory(None, None)
    clip: dict[str, float] = {}
    for border in ('begin', 'vae_encode', 'dit', 'vae_decode'):
      peaks.on_border(border, clip)
    self.assertEqual({}, clip)
    self.assertEqual(
        {
            'torch_max_memory_allocated_mib': None,
            'torch_max_memory_reserved_mib': None,
            'torch_stage_peaks_mib': None,
        },
        peaks.stats(),
    )


class HelpersTest(unittest.TestCase):

  def test_loaded_libraries_are_read_from_the_memory_map(self):
    maps = '\n'.join([
        '7f00-7f01 r-xp 00000000 08:01 1 /usr/lib/libcudart.so.12',
        '7f01-7f02 r-xp 00000000 08:01 2 /usr/lib/libcudart.so.12',
        '7f02-7f03 r-xp 00000000 08:01 3 /venv/flash_attn_2_cuda.cpython.so',
        '7f03-7f04 r-xp 00000000 08:01 4 /usr/lib/libc.so.6',
        '7f04-7f05 rw-p 00000000 00:00 0 [heap]',
        '7f05-7f06 rw-p 00000000 00:00 0',
        '7f06-7f07 r-xp 00000000 08:01 5 /lib/fused_layer_norm_cuda.so',
    ])
    self.assertEqual(
        [
            '/lib/fused_layer_norm_cuda.so',
            '/usr/lib/libcudart.so.12',
            '/venv/flash_attn_2_cuda.cpython.so',
        ],
        bench.read_loaded_libs(maps),
    )

  def test_pixel_stats(self):
    frames = np.array([[[[0, 10, 20]], [[30, 40, 250]]]], dtype=np.uint8)
    self.assertEqual(
        {
            'mean': float(frames.mean()),
            'std': float(frames.std()),
            'min': 0,
            'max': 250,
            'finite': False,
        },
        bench.pixel_stats(frames, False),
    )

  def test_requirements_file_lists_exact_pins_only(self):
    path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'requirements_seedvr2.txt'
    )
    with open(path, encoding='utf-8') as f:
      lines = f.read().splitlines()
    pins = [line for line in lines if not line.startswith('#')]
    self.assertGreaterEqual(len(pins), 10)
    for line in pins:
      self.assertRegex(line, r'^[A-Za-z0-9_.-]+==[^ ]+$')
    names = [line.split('==')[0] for line in pins]
    self.assertEqual(len(names), len(set(names)))
    for name in (
        'torch',
        'numpy',
        'pillow',
        'omegaconf',
        'einops',
        'rotary-embedding-torch',
    ):
      self.assertIn(name, names)
    # The kernels upstream needs are documented, not installed.
    self.assertNotIn('flash-attn', names)
    self.assertNotIn('apex', names)
    self.assertTrue(any(re.match(r'^#\s+flash-attn==', line) for line in lines))


if __name__ == '__main__':
  unittest.main()
