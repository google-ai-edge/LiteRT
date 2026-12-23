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
import dataclasses
import enum
import io
import json
import math
import os
import re
import shutil
import sys
import tempfile
import types
from typing import Any
import unittest
from unittest import mock
import warnings
import wave

import numpy as np
import torch

from litert.vendors.nvidia.benchmark.video.ltx25 import bench_ltx25_torch
from litert.vendors.nvidia.benchmark.video.ltx25 import make_ltx25_inputs
from litert.vendors.nvidia.benchmark.video.ltx25 import protocol
from litert.vendors.nvidia.benchmark.video.ltx25 import result as result_mod
from litert.vendors.nvidia.benchmark.video.ltx25 import testing

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
_MIB = 1024 * 1024


def _read_pcm16_wav_stats(path: str) -> dict[str, Any]:
  """Independently computes PCM16 peak and RMS dBFS from a written WAV."""
  with wave.open(path, 'rb') as wf:
    raw = wf.readframes(wf.getnframes())
  samples = np.frombuffer(raw, dtype='<i2').astype(np.int64)
  peak = int(np.max(np.abs(samples))) / 32768.0
  rms = math.sqrt(float(np.mean(samples * samples))) / 32768.0
  rms_dbfs = 20.0 * math.log10(max(rms, 1e-12))
  return {'rms_dbfs': rms_dbfs, 'peak': peak, 'finite': True}


class _FakeClock:
  """Monotonic fake clock advancing by fixed increments on every call."""

  def __init__(self, step_s: float = 0.01):
    self._t = 100.0
    self._step_s = step_s

  def advance(self, delta_s: float) -> None:
    self._t += delta_s

  def __call__(self) -> float:
    val = self._t
    self._t += self._step_s
    return val


class _FakeCudaAllocator:
  """Simulates torch.cuda peak counters with torch's reset semantics."""

  def __init__(self):
    self.current_alloc = 0
    self.current_resv = 0
    self.peak_alloc = 0
    self.peak_resv = 0
    self.resets = 0
    self.syncs = 0
    self.empty_cache_calls = 0

  def spike_mib(self, alloc_mib: float, resv_mib: float) -> None:
    alloc = int(alloc_mib * _MIB)
    resv = int(resv_mib * _MIB)
    self.peak_alloc = max(self.peak_alloc, alloc)
    self.peak_resv = max(self.peak_resv, resv)

  def reset_peak_memory_stats(self, device: Any = None) -> None:
    del device
    self.resets += 1
    self.peak_alloc = self.current_alloc
    self.peak_resv = self.current_resv

  def max_memory_allocated(self, device: Any = None) -> int:
    del device
    return self.peak_alloc

  def max_memory_reserved(self, device: Any = None) -> int:
    del device
    return self.peak_resv

  def synchronize(self, device: Any = None) -> None:
    del device
    self.syncs += 1

  def empty_cache(self) -> None:
    self.empty_cache_calls += 1


class _DeviceAgnosticTensor:
  """Tensor wrapper whose `.to(dtype=..., device=...)` stays on CPU."""

  def __init__(self, tensor: torch.Tensor):
    self._tensor = tensor

  def to(
      self, dtype: torch.dtype | None = None, device: Any = None
  ) -> torch.Tensor:
    del device
    return self._tensor.to(dtype=dtype) if dtype is not None else self._tensor


@dataclasses.dataclass(frozen=True)
class _FakeMask:
  tensor: torch.Tensor


@dataclasses.dataclass(frozen=True)
class _FakeLatentState:
  latent: torch.Tensor
  clean_latent: torch.Tensor
  denoise_mask: _FakeMask


@dataclasses.dataclass(frozen=True)
class _FakeAudio:
  waveform: torch.Tensor
  sampling_rate: Any


@dataclasses.dataclass(frozen=True)
class _FakePipelineOutput:
  video: Any
  audio: _FakeAudio
  num_frames: int
  tiling_config: Any


def _make_fake_upstream(
    *,
    clock: _FakeClock | None = None,
    diffusion_vae: bool = False,
    flat_video: bool = False,
    nonfinite_video: bool = False,
    silent_audio: bool = False,
    nonfinite_audio: bool = False,
    quiet_audio_by_clip: dict[int, str] | None = None,
    audio_sample_rate: Any = 24000,
    audio_num_samples: int = 2400,
    video_shape_override: tuple[int, int, int] | None = None,
    raise_in_stage: bool = False,
    raise_in_init: bool = False,
    cuda_alloc: _FakeCudaAllocator | None = None,
    stage_spikes_mib: dict[str, tuple[float, float]] | None = None,
) -> tuple[types.SimpleNamespace, dict[str, Any]]:
  """Builds a realistic fake upstream namespace mirroring LTX-2.5 interfaces."""
  state: dict[str, Any] = {
      'init_calls': [],
      'prompt_encoder_rebuilds': [],
      'quant_calls': [],
      'e3_calls': [],
      'sampler_kwargs_calls': [],
      'prompts_seen': [],
      'step_noise_draws': {'video': [], 'audio': []},
      'start_latents': [],
      'ancestral_loop_kwargs': [],
      'patch_check_inside_clip': [],
      'inference_mode_flags': [],
  }
  spikes = stage_spikes_mib or {}

  class FakeOffloadMode(enum.Enum):
    NONE = 'none'
    CPU = 'cpu'
    DISK = 'disk'

  class FakeQuantizationKind(enum.Enum):
    FP8_CAST = 'fp8-cast'
    FP8_SCALED_MM = 'fp8-scaled-mm'

    def to_policy(self, checkpoint_path: str | None = None) -> dict[str, Any]:
      policy = {'kind': self.value, 'checkpoint_path': checkpoint_path}
      state['quant_calls'].append(policy)
      return policy

  @dataclasses.dataclass(frozen=True)
  class FakeModelPaths:
    transformer_path: str | None
    text_encoder_path: str | None
    video_vae_path: str | None
    audio_vae_path: str | None

    @classmethod
    def from_split(cls, **kwargs: Any) -> 'FakeModelPaths':
      return cls(**kwargs)

    def transformer(self) -> str:
      assert self.transformer_path is not None
      return self.transformer_path

    def video_vae(self) -> str:
      assert self.video_vae_path is not None
      return self.video_vae_path

  class FakeModelRegistry:
    pass

  @dataclasses.dataclass(frozen=True)
  class FakeCompilationConfig:
    mode: str | None = None

  @dataclasses.dataclass(frozen=True)
  class FakeVideoPixelShape:
    batch: int
    frames: int
    height: int
    width: int
    fps: float

  @dataclasses.dataclass(frozen=True)
  class FakeVideoAudio:
    video: Any = None
    audio: Any = None

    def __iter__(self):
      return iter((self.video, self.audio))

  @contextlib.contextmanager
  def orig_gpu_model(model: Any, **_kwargs: Any):
    if clock:
      clock.advance(0.05)  # load
    try:
      yield model
    finally:
      if clock:
        clock.advance(0.02)  # unload

  @contextlib.contextmanager
  def orig_streaming_model(model: Any, **_kwargs: Any):
    if clock:
      clock.advance(0.06)
    try:
      yield model
    finally:
      if clock:
        clock.advance(0.03)

  prompt_encoder_mod = types.SimpleNamespace(
      gpu_model=orig_gpu_model, streaming_model=orig_streaming_model
  )
  diffusion_stage_mod = types.SimpleNamespace(
      gpu_model=orig_gpu_model, streaming_model=orig_streaming_model
  )
  video_decoder_mod = types.SimpleNamespace(gpu_model=orig_gpu_model)
  audio_decoder_mod = types.SimpleNamespace(gpu_model=orig_gpu_model)
  video_upsampler_mod = types.SimpleNamespace(gpu_model=orig_gpu_model)

  class FakeGaussianNoiser:
    def __init__(self, generator: Any):
      self.generator = generator

    def __call__(
        self, latent_state: _FakeLatentState, noise_scale: float = 1.0
    ):
      noise = torch.randn(
          latent_state.latent.shape,
          generator=self.generator,
          dtype=latent_state.latent.dtype,
      )
      latent = torch.lerp(
          latent_state.latent.float(), noise.float(), noise_scale
      )
      return dataclasses.replace(
          latent_state, latent=latent.to(latent_state.latent.dtype)
      )

  def fake_ancestral_loop(
      sigmas: torch.Tensor,
      video_state: _FakeLatentState,
      audio_state: _FakeLatentState,
      transformer: Any,
      denoiser: Any,
      v_context: Any = None,
      a_context: Any = None,
      noise_seed: int = 0,
      new_noise_fn: Any = None,
      model_dtype: torch.dtype = torch.bfloat16,
      eta: float = 1.0,
      s_noise: float = 1.0,
  ):
    del transformer, v_context, a_context, noise_seed
    state['ancestral_loop_kwargs'].append(
        {'has_custom_noise_fn': new_noise_fn is not None}
    )
    gen = torch.Generator(device='cpu').manual_seed(0)
    n_steps = len(sigmas) - 1
    for step_idx in range(n_steps):
      v_den, a_den = denoiser(video_state, audio_state, sigmas, step_idx)
      if clock:
        clock.advance(0.04)
      sigma = float(sigmas[step_idx].item())
      sigma_next = float(sigmas[step_idx + 1].item())
      if sigma_next == 0.0:
        video_state = dataclasses.replace(
            video_state, latent=v_den.to(model_dtype)
        )
        audio_state = dataclasses.replace(
            audio_state, latent=a_den.to(model_dtype)
        )
        break
      for mod_name, st, den in (
          ('video', video_state, v_den),
          ('audio', audio_state, a_den),
      ):
        if new_noise_fn is not None:
          n_t = new_noise_fn(st.latent, gen)
          state['step_noise_draws'][mod_name].append(n_t.clone())
        else:
          n_t = torch.randn(
              st.latent.shape, generator=gen, dtype=torch.float32
          )
        sd = sigma_next * (1.0 + (sigma_next / sigma - 1.0) * eta)
        r = sd / sigma
        x1 = r * st.latent.float() + (1.0 - r) * den.float()
        an = 1.0 - sigma_next
        ad = 1.0 - sd
        c = math.sqrt(max(0.0, sigma_next**2 - (sd**2) * (an**2) / (ad**2)))
        x_next = (an / ad) * x1 + n_t.float() * s_noise * c
        if mod_name == 'video':
          video_state = dataclasses.replace(
              video_state, latent=x_next.to(model_dtype)
          )
        else:
          audio_state = dataclasses.replace(
              audio_state, latent=x_next.to(model_dtype)
          )
    return FakeVideoAudio(video=video_state, audio=audio_state)

  def fake_euler_loop(
      sigmas, video_state, audio_state, transformer, denoiser, **_kw
  ):
    del transformer
    for step_idx in range(len(sigmas) - 1):
      v_den, a_den = denoiser(video_state, audio_state, sigmas, step_idx)
      if clock:
        clock.advance(0.04)
      video_state = dataclasses.replace(video_state, latent=v_den)
      audio_state = dataclasses.replace(audio_state, latent=a_den)
    return FakeVideoAudio(video=video_state, audio=audio_state)

  distilled_mod = types.SimpleNamespace(
      GaussianNoiser=FakeGaussianNoiser,
      euler_ancestral_denoising_loop=fake_ancestral_loop,
  )

  class FakePromptEncoder:
    def __init__(
        self, model_paths, dtype, device, registry=None, offload_mode=None
    ):
      self.model_paths = model_paths
      self.dtype = dtype
      self.device = device
      self.registry = registry
      self.offload_mode = offload_mode
      self.custom_attr = 'prompt_encoder_ok'
      state['prompt_encoder_rebuilds'].append(
          {'registry': registry, 'offload_mode': offload_mode}
      )

    def __call__(self, prompts, **_kw):
      state['prompts_seen'].append(list(prompts))
      if cuda_alloc is not None and 'prompt_encoder' in spikes:
        cuda_alloc.spike_mib(*spikes['prompt_encoder'])
      with prompt_encoder_mod.gpu_model('gemma'):
        if clock:
          clock.advance(0.10)
      with prompt_encoder_mod.gpu_model('proj'):
        if clock:
          clock.advance(0.03)
      return [
          types.SimpleNamespace(video_encoding='vctx', audio_encoding='actx')
      ]

  class FakeDiffusionStage:
    video_scale_factors = (8, 32, 32)
    extra_stage_attr = 'stage_ok'

    def __call__(
        self, *, denoiser, sigmas, noiser, modalities, loop=None, **_kw
    ):
      if raise_in_stage:
        raise RuntimeError('simulated stage crash')
      state['inference_mode_flags'].append(torch.is_inference_mode_enabled())
      state['patch_check_inside_clip'].append(
          distilled_mod.GaussianNoiser is not FakeGaussianNoiser
      )
      if cuda_alloc is not None and 'stage' in spikes:
        cuda_alloc.spike_mib(*spikes['stage'])
      with diffusion_stage_mod.gpu_model('dit'):
        v_state = noiser(modalities.video, noise_scale=1.0)
        a_state = noiser(modalities.audio, noise_scale=1.0)
        state['start_latents'].append(
            (v_state.latent.clone(), a_state.latent.clone())
        )
        run_loop = loop or fake_euler_loop
        return run_loop(
            sigmas=sigmas,
            video_state=v_state,
            audio_state=a_state,
            transformer='dit',
            denoiser=denoiser,
        )

  class FakeVideoUpsampler:
    extra_up_attr = 'up_ok'

    def __call__(self, x):
      with video_upsampler_mod.gpu_model('upsampler'):
        if clock:
          clock.advance(0.05)
      return x

  class FakeVideoDecoder:
    extra_vdec_attr = 'vdec_ok'

    def __call__(self, latent, tiling, gen, **_kw):
      del tiling, gen
      if video_shape_override is not None:
        f, h, w = video_shape_override
      else:
        f, h, w = latent['frames'], latent['height'], latent['width']

      def _gen_frames():
        if cuda_alloc is not None and 'video_decoder' in spikes:
          cuda_alloc.spike_mib(*spikes['video_decoder'])
        with video_decoder_mod.gpu_model('vdec'):
          if clock:
            clock.advance(0.08)
          if nonfinite_video:
            frame = torch.full((f, h, w, 3), 0.5, dtype=torch.float32)
            frame[0, 0, 0, 0] = float('nan')
            yield frame
          elif flat_video:
            yield torch.full((f, h, w, 3), 0.5, dtype=torch.float32)
          else:
            yy = torch.linspace(0.0, 1.0, h).view(1, h, 1, 1)
            xx = torch.linspace(0.0, 1.0, w).view(1, 1, w, 1)
            tt = torch.linspace(0.0, 0.3, f).view(f, 1, 1, 1)
            r = (xx + tt).clamp(0.0, 1.0)
            g = (yy + tt).clamp(0.0, 1.0)
            b = (1.0 - xx).clamp(0.0, 1.0)
            yield torch.cat(
                [
                    r.expand(f, h, w, 1),
                    g.expand(f, h, w, 1),
                    b.expand(f, h, w, 1),
                ],
                dim=-1,
            ).contiguous()

      return _gen_frames()

  class FakeAudioDecoder:
    extra_adec_attr = 'adec_ok'

    def __init__(self):
      self._call_count = 0

    def __call__(self, latent):
      del latent
      clip_idx = self._call_count
      self._call_count += 1
      if cuda_alloc is not None and 'audio_decoder' in spikes:
        cuda_alloc.spike_mib(*spikes['audio_decoder'])
      with audio_decoder_mod.gpu_model('adec'):
        if clock:
          clock.advance(0.03)
        quiet_mode = (quiet_audio_by_clip or {}).get(clip_idx, '')
        if audio_num_samples == 0:
          waveform = torch.zeros((2, 0), dtype=torch.float32)
        elif nonfinite_audio:
          waveform = torch.full((2, audio_num_samples), float('nan'))
        elif silent_audio:
          waveform = torch.zeros((2, audio_num_samples), dtype=torch.float32)
        elif quiet_mode == '70db':
          t = torch.linspace(0.0, 1.0, audio_num_samples, dtype=torch.float32)
          tone = 0.00045 * torch.sin(2.0 * math.pi * 440.0 * t)
          waveform = torch.stack([tone, tone], dim=0)
        elif quiet_mode == '110db':
          waveform = torch.zeros((2, audio_num_samples), dtype=torch.float32)
          n_nz = max(1, round(audio_num_samples / 1000.0))
          waveform[:, :n_nz] = 0.0001
        elif quiet_mode == 'sub_lsb':
          waveform = torch.full(
              (2, audio_num_samples), 1e-5, dtype=torch.float32
          )
        elif quiet_mode == 'one_lsb':
          waveform = torch.full(
              (2, audio_num_samples), 1.0 / 32767.0, dtype=torch.float32
          )
        elif quiet_mode == 'exact60':
          # 15625 frames with frame 0 = 4096/32767 -> exact int16 4096 ->
          # rms = (4096 / sqrt(15625)) / 32768 = 0.001 -> exact -60.0 dBFS.
          waveform = torch.zeros((2, audio_num_samples), dtype=torch.float32)
          waveform[:, 0] = 4096.0 / 32767.0
        elif quiet_mode == 'partial_nan':
          t = torch.linspace(0.0, 1.0, audio_num_samples, dtype=torch.float32)
          tone = 0.25 * torch.sin(2.0 * math.pi * 440.0 * t)
          waveform = torch.stack([tone, tone], dim=0)
          waveform[0, 0] = float('nan')
        elif quiet_mode == 'partial_inf':
          t = torch.linspace(0.0, 1.0, audio_num_samples, dtype=torch.float32)
          tone = 0.25 * torch.sin(2.0 * math.pi * 440.0 * t)
          waveform = torch.stack([tone, tone], dim=0)
          waveform[0, 0] = float('inf')
        else:
          t = torch.linspace(0.0, 1.0, audio_num_samples, dtype=torch.float32)
          tone = 0.25 * torch.sin(2.0 * math.pi * 440.0 * t)
          waveform = torch.stack([tone, tone], dim=0)
        return _FakeAudio(waveform=waveform, sampling_rate=audio_sample_rate)

  class FakeDistilledPipeline:
    def __init__(self, **kwargs: Any):
      if raise_in_init:
        raise RuntimeError('unsupported INT8 checkpoint format')
      state['init_calls'].append(kwargs)
      self.device = kwargs['device']
      self.dtype = torch.bfloat16
      self.use_ancestral_sampler = True
      self.prompt_encoder = FakePromptEncoder(
          kwargs['model_paths'],
          self.dtype,
          self.device,
          registry=kwargs['registry'],
          offload_mode=kwargs['offload_mode'],
      )
      self.stage = FakeDiffusionStage()
      self.upsampler = FakeVideoUpsampler()
      self.video_decoder = FakeVideoDecoder()
      self.audio_decoder = FakeAudioDecoder()

    def _prepare_run(self, **kwargs: Any):
      state['e3_calls'].append(('_prepare_run', dict(kwargs)))
      (ctx_p,) = self.prompt_encoder([kwargs['prompt']])
      gen = torch.Generator(device='cpu').manual_seed(kwargs['seed'])
      noiser = distilled_mod.GaussianNoiser(generator=gen)
      return types.SimpleNamespace(
          generator=gen,
          noiser=noiser,
          dtype=self.dtype,
          vae_dtype=self.dtype,
          images=[],
          video_context=ctx_p.video_encoding,
          audio_context=ctx_p.audio_encoding,
          num_frames=kwargs['num_frames'],
          tiling_config=kwargs['tiling_config'],
          chunk_config=None,
      )

    def _video_conditionings(self, images, num_frames):
      del images, num_frames
      return lambda _chunk: []

    def _sampler_kwargs(self, seed: int, offset: int) -> dict[str, Any]:
      state['sampler_kwargs_calls'].append((seed, offset))

      def _loop(sigmas, video_state, audio_state, transformer, denoiser, **_kw):
        return distilled_mod.euler_ancestral_denoising_loop(
            sigmas=sigmas,
            video_state=video_state,
            audio_state=audio_state,
            transformer=transformer,
            denoiser=denoiser,
            noise_seed=seed + offset,
            model_dtype=self.dtype,
            eta=1.0,
            s_noise=1.0,
        )

      return {'loop': _loop}

    def __call__(self, **kwargs: Any):
      ctx = self._prepare_run(
          prompt=kwargs['prompt'],
          seed=kwargs['seed'],
          height=kwargs['height'],
          width=kwargs['width'],
          frame_rate=kwargs['frame_rate'],
          num_frames=kwargs['num_frames'],
          tiling_config='auto',
      )
      prof = protocol.make_profile(
          kwargs['num_frames'],
          kwargs['height'],
          kwargs['width'],
          kwargs['frame_rate'],
      )
      tv = protocol.video_tokens(prof)
      ta = protocol.audio_tokens(prof)
      v_st = _FakeLatentState(
          torch.zeros((1, tv, 128), dtype=self.dtype),
          torch.zeros((1, tv, 128), dtype=self.dtype),
          _FakeMask(torch.ones((1, tv, 1))),
      )
      a_st = _FakeLatentState(
          torch.zeros((1, ta, 128), dtype=self.dtype),
          torch.zeros((1, ta, 128), dtype=self.dtype),
          _FakeMask(torch.ones((1, ta, 1))),
      )
      denoiser = lambda vs, as_, _s, _i: (vs.latent * 0.5, as_.latent * 0.5)
      self.stage(
          denoiser=denoiser,
          sigmas=torch.tensor(protocol.SIGMAS, dtype=torch.float32),
          noiser=ctx.noiser,
          modalities=FakeVideoAudio(video=v_st, audio=a_st),
          **self._sampler_kwargs(kwargs['seed'], 10000),
      )
      self.upsampler(v_st.latent)
      self.stage(
          denoiser=denoiser,
          sigmas=torch.tensor(protocol.STAGE2_SIGMAS, dtype=torch.float32),
          noiser=ctx.noiser,
          modalities=FakeVideoAudio(video=v_st, audio=a_st),
          **self._sampler_kwargs(kwargs['seed'], 20000),
      )
      frames_batches = list(
          self.video_decoder(
              {
                  'frames': kwargs['num_frames'],
                  'height': kwargs['height'],
                  'width': kwargs['width'],
              },
              None,
              ctx.generator,
          )
      )
      audio_out = self.audio_decoder(a_st.latent)
      return _FakePipelineOutput(
          video=iter(frames_batches),
          audio=audio_out,
          num_frames=kwargs['num_frames'],
          tiling_config=None,
      )

  def generate_uniform_chunks(**kwargs: Any):
    state['e3_calls'].append(('generate_uniform_chunks', dict(kwargs)))

    def _gen():
      target = kwargs['target']
      prof = protocol.make_profile(
          target.frames, target.height, target.width, target.fps
      )
      tv = protocol.video_tokens(prof)
      ta = protocol.audio_tokens(prof)
      yield types.SimpleNamespace(
          video=_FakeLatentState(
              torch.zeros((1, tv, 128), dtype=kwargs['dtype']),
              torch.zeros((1, tv, 128), dtype=kwargs['dtype']),
              _FakeMask(torch.ones((1, tv, 1))),
          ),
          audio=_FakeLatentState(
              torch.zeros((1, ta, 128), dtype=kwargs['dtype']),
              torch.zeros((1, ta, 128), dtype=kwargs['dtype']),
              _FakeMask(torch.ones((1, ta, 1))),
          ),
          pixel_meta={
              'frames': target.frames,
              'height': target.height,
              'width': target.width,
          },
      )

    return _gen()

  def denoise_chunks(
      chunks, stage, *, sigmas, noiser, fps, noise_scale, loop=None
  ):
    state['e3_calls'].append((
        'denoise_chunks',
        {
            'sigmas': sigmas.clone(),
            'fps': fps,
            'noise_scale': noise_scale,
            'has_loop': loop is not None,
        },
    ))

    def _gen():
      denoiser = lambda vs, as_, _s, _i: (vs.latent * 0.5, as_.latent * 0.5)
      for ch in chunks:
        vs, as_ = stage(
            denoiser=denoiser,
            sigmas=sigmas,
            noiser=noiser,
            modalities=FakeVideoAudio(video=ch.video, audio=ch.audio),
            loop=loop,
        )
        yield types.SimpleNamespace(
            video=ch.pixel_meta, audio=as_.latent, video_latent=vs.latent
        )

    return _gen()

  def decode_chunks(
      chunks,
      video_decoder,
      audio_decoder,
      *,
      fps,
      tiling_config,
      generator,
      dtype,
      keyframes,
  ):
    state['e3_calls'].append((
        'decode_chunks',
        {
            'fps': fps,
            'tiling_config': tiling_config,
            'dtype': dtype,
            'keyframes': keyframes,
        },
    ))

    def _gen():
      for ch in chunks:
        frames = torch.cat(
            list(video_decoder(ch.video, tiling_config, generator)), dim=0
        )
        audio = audio_decoder(ch.audio)
        yield types.SimpleNamespace(video=frames, audio=audio)

    return _gen()

  def pipeline_output_from_chunks(chunks, *, num_frames, tiling_config):
    state['e3_calls'].append((
        'pipeline_output_from_chunks',
        {'num_frames': num_frames, 'tiling_config': tiling_config},
    ))
    segs = list(chunks)
    return _FakePipelineOutput(
        video=iter([s.video for s in segs]),
        audio=segs[0].audio,
        num_frames=num_frames,
        tiling_config=tiling_config,
    )

  distilled_sigmas = _DeviceAgnosticTensor(
      torch.tensor(protocol.SIGMAS, dtype=torch.float32)
  )
  ns = types.SimpleNamespace(
      distilled=distilled_mod,
      prompt_encoder_mod=prompt_encoder_mod,
      diffusion_stage_mod=diffusion_stage_mod,
      video_decoder_mod=video_decoder_mod,
      audio_decoder_mod=audio_decoder_mod,
      video_upsampler_mod=video_upsampler_mod,
      DistilledPipeline=FakeDistilledPipeline,
      ModelPaths=FakeModelPaths,
      OffloadMode=FakeOffloadMode,
      PromptEncoder=FakePromptEncoder,
      QuantizationKind=FakeQuantizationKind,
      CompilationConfig=FakeCompilationConfig,
      ModelRegistry=FakeModelRegistry,
      VideoPixelShape=FakeVideoPixelShape,
      VideoAudio=FakeVideoAudio,
      AUTO_TILING='auto_tiling',
      generate_uniform_chunks=generate_uniform_chunks,
      denoise_chunks=denoise_chunks,
      decode_chunks=decode_chunks,
      pipeline_output_from_chunks=pipeline_output_from_chunks,
      euler_denoising_loop=fake_euler_loop,
      DISTILLED_SIGMAS=distilled_sigmas,
      ANCESTRAL_NOISE_SEED_OFFSET=10000,
      is_diffusion_video_vae=lambda _p: diffusion_vae,
  )
  return ns, state


class TorchDriverTestCase(unittest.TestCase):

  def setUp(self):
    super().setUp()
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.tmp = tmp.name
    # Non-square profile (H=64 != W=128; Tv=16 != Ta=9) catches H/W swaps.
    self.inputs_dir = os.path.join(self.tmp, 'inputs')
    self.profile = protocol.make_profile(9, 64, 128, 24.0)
    make_ltx25_inputs.write_inputs(self.inputs_dir, self.profile, k=8)

    self.ltx_dir = os.path.join(self.tmp, 'fake_ltx')
    os.makedirs(self.ltx_dir)
    for rel_path in bench_ltx25_torch.UPSTREAM_FILES_SHA256:
      full = os.path.join(self.ltx_dir, rel_path)
      os.makedirs(os.path.dirname(full), exist_ok=True)
      with open(full, 'wb') as f:
        f.write(b'stub\n')

    self.model_files: dict[str, str] = {}
    for name in (
        'dit.safetensors',
        'gemma.safetensors',
        'vvae.safetensors',
        'avae.safetensors',
        'up.safetensors',
    ):
      p = os.path.join(self.tmp, name)
      with open(p, 'wb') as f:
        f.write(b'weights')
      self.model_files[name] = p

  def _base_argv(
      self, out_dir: str, extra: list[str] | None = None
  ) -> list[str]:
    smi = testing.program_argv('fake_nvidia_smi')
    argv = [
        '--ltx_dir',
        self.ltx_dir,
        '--transformer',
        self.model_files['dit.safetensors'],
        '--text_encoder',
        self.model_files['gemma.safetensors'],
        '--video_vae',
        self.model_files['vvae.safetensors'],
        '--audio_vae',
        self.model_files['avae.safetensors'],
        '--inputs_dir',
        self.inputs_dir,
        '--out_dir',
        out_dir,
        '--allow_unpinned_upstream',
        '--vram_interval_ms',
        '20',
    ]
    for token in smi:
      argv.extend(['--nvidia_smi_cmd', token])
    if extra:
      argv.extend(extra)
    return argv

  def _make_factory(
      self,
      ns: types.SimpleNamespace,
      clock: _FakeClock | None = None,
      device_override: Any = None,
  ):
    dev = torch.device('cpu') if device_override is None else device_override
    clk = clock if clock is not None else _FakeClock()

    def _factory(args, plan, od):
      return bench_ltx25_torch.TorchLtx25Backend(
          args,
          plan,
          od,
          upstream_loader=lambda _d: ns,
          clock=clk,
          device_override=dev,
      )

    return _factory


class TorchBackendMechanicsTest(TorchDriverTestCase):

  def test_three_section3_presets_map_to_upstream_args(self):
    cases = (
        ([], 'eager_fp8', 'fp8-cast', 'none', 'cpu', None),
        (
            [
                '--quantization',
                'none',
                '--offload',
                'cpu',
                '--text_encoder_offload',
                'cpu',
                '--spatial_upsampler',
                self.model_files['up.safetensors'],
            ],
            'eager_stream',
            None,
            'cpu',
            'cpu',
            self.model_files['up.safetensors'],
        ),
        (
            [
                '--quantization',
                'none',
                '--offload',
                'none',
                '--text_encoder_offload',
                'none',
            ],
            'eager',
            None,
            'none',
            'none',
            None,
        ),
    )
    for (
        extra,
        expected_mode,
        exp_quant,
        exp_offload,
        exp_te_offload,
        exp_up,
    ) in cases:
      with self.subTest(mode=expected_mode):
        out_dir = os.path.join(self.tmp, f'run_{expected_mode}')
        ns, state = _make_fake_upstream(clock=_FakeClock())
        code = bench_ltx25_torch.main(
            self._base_argv(
                out_dir, ['--num_warmup', '0', '--num_timed', '1'] + extra
            ),
            backend_factory=self._make_factory(ns),
        )
        self.assertEqual(0, code)
        self.assertEqual(1, len(state['init_calls']))
        init_kw = state['init_calls'][0]
        # Verify exact flag -> ModelPaths mapping (no swaps).
        mp = init_kw['model_paths']
        self.assertEqual(
            os.path.abspath(self.model_files['dit.safetensors']),
            mp.transformer_path,
        )
        self.assertEqual(
            os.path.abspath(self.model_files['gemma.safetensors']),
            mp.text_encoder_path,
        )
        self.assertEqual(
            os.path.abspath(self.model_files['vvae.safetensors']),
            mp.video_vae_path,
        )
        self.assertEqual(
            os.path.abspath(self.model_files['avae.safetensors']),
            mp.audio_vae_path,
        )
        expected_upsampler = os.path.abspath(
            exp_up or self.model_files['vvae.safetensors']
        )
        self.assertEqual(expected_upsampler, init_kw['spatial_upsampler_path'])
        self.assertEqual([], init_kw['loras'])
        self.assertIsNone(init_kw['compilation_config'])
        if exp_quant is None:
          self.assertIsNone(init_kw['quantization'])
        else:
          self.assertEqual(exp_quant, init_kw['quantization']['kind'])
          self.assertEqual(
              os.path.abspath(self.model_files['dit.safetensors']),
              init_kw['quantization']['checkpoint_path'],
          )
        self.assertEqual(exp_offload, init_kw['offload_mode'].value)
        rebuild = state['prompt_encoder_rebuilds'][-1]
        self.assertIs(init_kw['registry'], rebuild['registry'])
        self.assertEqual(exp_te_offload, rebuild['offload_mode'].value)
        res = result_mod.load_result(os.path.join(out_dir, 'result.json'))
        self.assertEqual(expected_mode, res['config']['mode'])

  def test_e3_sequence_canonical_noise_timings_outputs_and_restoration(self):
    out_dir = os.path.join(self.tmp, 'run_e3')
    clk = _FakeClock()
    ns, state = _make_fake_upstream(clock=clk)
    orig_noiser = ns.distilled.GaussianNoiser
    orig_loop = ns.distilled.euler_ancestral_denoising_loop
    orig_gpu_model = ns.prompt_encoder_mod.gpu_model
    orig_stream = ns.diffusion_stage_mod.streaming_model

    code = bench_ltx25_torch.main(
        self._base_argv(out_dir, ['--num_warmup', '1', '--num_timed', '4']),
        backend_factory=self._make_factory(ns, clock=clk),
    )
    self.assertEqual(0, code)
    # Module attributes restored after success.
    self.assertIs(orig_noiser, ns.distilled.GaussianNoiser)
    self.assertIs(orig_loop, ns.distilled.euler_ancestral_denoising_loop)
    self.assertIs(orig_gpu_model, ns.prompt_encoder_mod.gpu_model)
    self.assertIs(orig_stream, ns.diffusion_stage_mod.streaming_model)
    self.assertEqual([True] * 5, state['patch_check_inside_clip'])
    self.assertEqual([True] * 5, state['inference_mode_flags'])

    # E3 sequence AND arguments verified for every clip.
    prompts = protocol.load_prompts(
        os.path.join(self.inputs_dir, 'prompts.txt')
    )
    self.assertEqual(25, len(state['e3_calls']))
    self.assertEqual(
        [(c, ns.ANCESTRAL_NOISE_SEED_OFFSET) for c in range(5)],
        state['sampler_kwargs_calls'],
    )
    for c in range(5):
      chunk = state['e3_calls'][c * 5 : (c + 1) * 5]
      self.assertEqual(
          [
              '_prepare_run',
              'generate_uniform_chunks',
              'denoise_chunks',
              'decode_chunks',
              'pipeline_output_from_chunks',
          ],
          [name for name, _ in chunk],
      )
      prep = chunk[0][1]
      self.assertEqual(prompts[c % 4], prep['prompt'])
      self.assertEqual(c, prep['seed'])
      self.assertEqual(64, prep['height'])
      self.assertEqual(128, prep['width'])
      self.assertEqual(24.0, prep['frame_rate'])
      self.assertEqual([], prep['images'])
      self.assertIsNone(prep['color_space'])
      self.assertEqual(9, prep['num_frames'])
      self.assertIsNone(prep['vae_dtype'])
      self.assertEqual(ns.AUTO_TILING, prep['tiling_config'])
      self.assertIs(False, prep['enhance_prompt'])
      self.assertIs(False, prep['enhance_static_cache'])
      self.assertEqual(0, prep['generated_keyframes'])
      self.assertIs(False, prep['decode_with_keyframes'])
      self.assertIsNone(prep['chunk_config'])

      gen_kw = chunk[1][1]
      self.assertEqual(
          ns.VideoPixelShape(1, 9, 64, 128, 24.0), gen_kw['target']
      )
      self.assertEqual((8, 32, 32), gen_kw['video_scale_factors'])
      self.assertEqual(0, gen_kw['generated_keyframes'])
      self.assertEqual(torch.bfloat16, gen_kw['dtype'])

      den_kw = chunk[2][1]
      self.assertEqual(torch.float32, den_kw['sigmas'].dtype)
      np.testing.assert_allclose(den_kw['sigmas'].numpy(), protocol.SIGMAS)
      self.assertEqual(24.0, den_kw['fps'])
      self.assertEqual(1.0, den_kw['noise_scale'])
      self.assertTrue(den_kw['has_loop'])

      dec_kw = chunk[3][1]
      self.assertEqual(24.0, dec_kw['fps'])
      self.assertEqual(ns.AUTO_TILING, dec_kw['tiling_config'])
      self.assertEqual(torch.bfloat16, dec_kw['dtype'])
      self.assertIs(False, dec_kw['keyframes'])

      out_kw = chunk[4][1]
      self.assertEqual(9, out_kw['num_frames'])
      self.assertEqual(ns.AUTO_TILING, out_kw['tiling_config'])

    # Prompts cycle i mod 4 across 5 clips: 0, 1, 2, 3, 0.
    self.assertEqual(
        [[prompts[i % 4]] for i in range(5)], state['prompts_seen']
    )

    # Canonical start & step noise match the files exactly (float32).
    v_init = np.load(
        os.path.join(self.inputs_dir, protocol.VIDEO_INIT_NOISE_FILE)
    )
    a_init = np.load(
        os.path.join(self.inputs_dir, protocol.AUDIO_INIT_NOISE_FILE)
    )
    v_step = np.load(
        os.path.join(self.inputs_dir, protocol.VIDEO_STEP_NOISE_FILE)
    )
    a_step = np.load(
        os.path.join(self.inputs_dir, protocol.AUDIO_STEP_NOISE_FILE)
    )
    for clip_idx in range(5):
      v_start, a_start = state['start_latents'][clip_idx]
      np.testing.assert_allclose(
          v_start[0].float().numpy(),
          torch.from_numpy(v_init[clip_idx]).to(torch.bfloat16).float().numpy(),
      )
      np.testing.assert_allclose(
          a_start[0].float().numpy(),
          torch.from_numpy(a_init[clip_idx]).to(torch.bfloat16).float().numpy(),
      )
      for step_idx in range(7):
        draw_v = state['step_noise_draws']['video'][clip_idx * 7 + step_idx]
        draw_a = state['step_noise_draws']['audio'][clip_idx * 7 + step_idx]
        self.assertEqual(torch.float32, draw_v.dtype)
        self.assertEqual(torch.float32, draw_a.dtype)
        np.testing.assert_array_equal(
            draw_v[0].numpy(), v_step[clip_idx, step_idx]
        )
        np.testing.assert_array_equal(
            draw_a[0].numpy(), a_step[clip_idx, step_idx]
        )

    res = result_mod.load_result(os.path.join(out_dir, 'result.json'))
    self.assertEqual(
        ['E1', 'E2', 'E3', 'E4', 'E5', 'E6'], res['config']['deviations']
    )
    self.assertEqual(5, len(res['clips']))
    for clip in res['clips']:
      self.assertEqual(8, len(clip['denoise_step_ms']))
      self.assertGreater(clip['load_ms'], 0.0)
      self.assertGreater(clip['unload_ms'], 0.0)
      self.assertGreater(clip['postprocess_ms'], 0.0)
      self.assertGreater(clip['write_ms'], 0.0)
      self.assertAlmostEqual(
          clip['total_ms'],
          clip['exec_ms']
          + clip['load_ms']
          + clip['unload_ms']
          + clip['other_ms'],
          places=5,
      )
      clip_dir = os.path.join(out_dir, clip['video_dir'])
      for f_idx in range(9):
        fpath = os.path.join(clip_dir, f'frame_{f_idx:05d}.png')
        # PNG (width, height) == (128, 64).
        self.assertEqual((128, 64), protocol.read_png_size(fpath))
      wav_info = protocol.read_wav_info(os.path.join(out_dir, clip['audio']))
      self.assertEqual(
          (24000, 2, 2),
          (wav_info.sample_rate, wav_info.channels, wav_info.sample_width),
      )

  def test_canonical_noiser_l5_formula_with_nontrivial_state_and_scale(self):
    rng = np.random.RandomState(42)
    v_noise = rng.standard_normal((16, 128)).astype(np.float32)
    a_noise = rng.standard_normal((9, 128)).astype(np.float32)
    latent = rng.standard_normal((1, 16, 128)).astype(np.float32)
    clean = rng.standard_normal((1, 16, 128)).astype(np.float32)
    mask_vals = np.linspace(0.0, 1.0, 16, dtype=np.float32).reshape(1, 16, 1)

    for noise_scale in (0.5, 1.0):
      with self.subTest(noise_scale=noise_scale):
        noiser_cls = bench_ltx25_torch.make_canonical_noiser_cls(
            torch.from_numpy(v_noise), torch.from_numpy(a_noise), torch
        )
        noiser = noiser_cls(None)
        st = _FakeLatentState(
            latent=torch.from_numpy(latent.copy()),
            clean_latent=torch.from_numpy(clean.copy()),
            denoise_mask=_FakeMask(torch.from_numpy(mask_vals.copy())),
        )
        out = noiser(st, noise_scale=noise_scale)
        # L5: lerp(clean, lerp(latent, noise, noise_scale), mask).
        blended = latent + (v_noise[None, :, :] - latent) * noise_scale
        expected = clean + (blended - clean) * mask_vals
        np.testing.assert_allclose(
            out.latent.numpy(), expected, rtol=1e-6, atol=1e-6
        )
        np.testing.assert_array_equal(out.clean_latent.numpy(), clean)

  def test_ancestral_step_numeric_reference_via_canonical_noise_driver(self):
    # Exercises install_canonical_noise + CanonicalGaussianNoiser +
    # CanonicalStepNoiseProvider through the patched ancestral loop and
    # compares final video & audio latents against an independent NumPy ref.
    v_init_all = np.load(
        os.path.join(self.inputs_dir, protocol.VIDEO_INIT_NOISE_FILE)
    )
    a_init_all = np.load(
        os.path.join(self.inputs_dir, protocol.AUDIO_INIT_NOISE_FILE)
    )
    v_step_all = np.load(
        os.path.join(self.inputs_dir, protocol.VIDEO_STEP_NOISE_FILE)
    )
    a_step_all = np.load(
        os.path.join(self.inputs_dir, protocol.AUDIO_STEP_NOISE_FILE)
    )
    v_init_np, a_init_np = v_init_all[0], a_init_all[0]
    v_step_np, a_step_np = v_step_all[0], a_step_all[0]

    ns, _ = _make_fake_upstream()
    tv, ta = v_init_np.shape[0], a_init_np.shape[0]
    v_lat0 = np.full((1, tv, 128), 0.2, dtype=np.float32)
    a_lat0 = np.full((1, ta, 128), -0.3, dtype=np.float32)
    v_clean = np.full((1, tv, 128), 0.1, dtype=np.float32)
    a_clean = np.full((1, ta, 128), -0.1, dtype=np.float32)
    v_mask = np.linspace(0.25, 1.0, tv, dtype=np.float32).reshape(1, tv, 1)
    a_mask = np.linspace(0.5, 1.0, ta, dtype=np.float32).reshape(1, ta, 1)

    with bench_ltx25_torch.install_canonical_noise(
        ns,
        torch.from_numpy(v_init_np),
        torch.from_numpy(a_init_np),
        torch.from_numpy(v_step_np),
        torch.from_numpy(a_step_np),
        torch,
    ):
      noiser = ns.distilled.GaussianNoiser(generator=None)
      v_st = noiser(
          _FakeLatentState(
              torch.from_numpy(v_lat0.copy()),
              torch.from_numpy(v_clean.copy()),
              _FakeMask(torch.from_numpy(v_mask.copy())),
          ),
          noise_scale=0.75,
      )
      a_st = noiser(
          _FakeLatentState(
              torch.from_numpy(a_lat0.copy()),
              torch.from_numpy(a_clean.copy()),
              _FakeMask(torch.from_numpy(a_mask.copy())),
          ),
          noise_scale=1.0,
      )
      denoiser = lambda vs, as_, _s, _i: (vs.latent * 0.5, as_.latent * 0.25)
      out = ns.distilled.euler_ancestral_denoising_loop(
          sigmas=torch.tensor(protocol.SIGMAS, dtype=torch.float32),
          video_state=v_st,
          audio_state=a_st,
          transformer=None,
          denoiser=denoiser,
          model_dtype=torch.float32,
          eta=1.0,
          s_noise=1.0,
      )

    # Independent NumPy reference from canonical .npy files + L5/L6 formulas.
    def _ref_run(lat0, clean, mask, init_n, step_n, scale, den_coeff):
      x = clean + (lat0 + (init_n[None, :, :] - lat0) * scale - clean) * mask
      sigmas = protocol.SIGMAS
      for idx in range(len(sigmas) - 1):
        s, sn = float(sigmas[idx]), float(sigmas[idx + 1])
        x0 = x * den_coeff
        if sn == 0.0:
          x = x0
          break
        sd = sn * (1.0 + (sn / s - 1.0))
        r = sd / s
        x1 = r * x + (1.0 - r) * x0
        an, ad = 1.0 - sn, 1.0 - sd
        c = math.sqrt(max(0.0, sn**2 - (sd**2) * (an**2) / (ad**2)))
        x = (an / ad) * x1 + step_n[idx][None, :, :] * c
      return x

    exp_v = _ref_run(v_lat0, v_clean, v_mask, v_init_np, v_step_np, 0.75, 0.5)
    exp_a = _ref_run(a_lat0, a_clean, a_mask, a_init_np, a_step_np, 1.0, 0.25)
    np.testing.assert_allclose(
        out.video.latent.numpy(), exp_v, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        out.audio.latent.numpy(), exp_a, rtol=1e-5, atol=1e-5
    )

  def test_whole_run_torch_peak_survives_per_stage_resets(self):
    # F1 regression: stage peak 20000 MiB must survive subsequent resets
    # in video_decoder (3000 MiB) and audio_decoder (500 MiB).
    alloc = _FakeCudaAllocator()
    spikes = {
        'prompt_encoder': (4000.0, 4200.0),
        'stage': (20000.0, 21000.0),
        'video_decoder': (3000.0, 3100.0),
        'audio_decoder': (500.0, 600.0),
    }
    out_dir = os.path.join(self.tmp, 'run_cuda_peaks')
    ns, _ = _make_fake_upstream(
        clock=_FakeClock(), cuda_alloc=alloc, stage_spikes_mib=spikes
    )
    fake_cuda_dev = types.SimpleNamespace(type='cuda', index=0)
    with (
        mock.patch.object(torch.cuda, 'synchronize', alloc.synchronize),
        mock.patch.object(
            torch.cuda,
            'reset_peak_memory_stats',
            alloc.reset_peak_memory_stats,
        ),
        mock.patch.object(
            torch.cuda, 'max_memory_allocated', alloc.max_memory_allocated
        ),
        mock.patch.object(
            torch.cuda, 'max_memory_reserved', alloc.max_memory_reserved
        ),
        mock.patch.object(torch.cuda, 'empty_cache', alloc.empty_cache),
    ):
      code = bench_ltx25_torch.main(
          self._base_argv(out_dir, ['--num_warmup', '0', '--num_timed', '1']),
          backend_factory=self._make_factory(ns, device_override=fake_cuda_dev),
      )
    self.assertEqual(0, code)
    self.assertGreater(alloc.resets, 0)
    self.assertGreater(alloc.syncs, 0)
    self.assertGreater(alloc.empty_cache_calls, 0)
    res = result_mod.load_result(os.path.join(out_dir, 'result.json'))
    self.assertEqual(20000.0, res['vram']['torch_max_memory_allocated_mib'])
    self.assertEqual(21000.0, res['vram']['torch_max_memory_reserved_mib'])
    stage_peaks = res['vram']['torch_stage_peaks_mib']
    self.assertEqual(4000.0, stage_peaks['prompt_encoder'])
    self.assertEqual(20000.0, stage_peaks['stage'])
    self.assertEqual(3000.0, stage_peaks['video_decoder'])
    self.assertEqual(500.0, stage_peaks['audio_decoder'])

  def test_canonical_noise_error_conditions_and_exception_restoration(self):
    v_init = torch.zeros((16, 128), dtype=torch.float32)
    a_init = torch.zeros((9, 128), dtype=torch.float32)
    noiser_cls = bench_ltx25_torch.make_canonical_noiser_cls(
        v_init, a_init, torch
    )
    noiser = noiser_cls(None)
    st_bad = _FakeLatentState(
        torch.zeros((1, 13, 128)),
        torch.zeros((1, 13, 128)),
        _FakeMask(torch.ones((1, 13, 1))),
    )
    with self.assertRaisesRegex(ValueError, 'unexpected token count 13'):
      noiser(st_bad)
    st_v = _FakeLatentState(
        torch.zeros((1, 16, 128)),
        torch.zeros((1, 16, 128)),
        _FakeMask(torch.ones((1, 16, 1))),
    )
    noiser(st_v)
    with self.assertRaisesRegex(RuntimeError, 'duplicate start noise'):
      noiser(st_v)

    step_prov = bench_ltx25_torch.CanonicalStepNoiseProvider(
        torch.zeros((7, 16, 128)), torch.zeros((7, 9, 128)), torch
    )
    for _ in range(7):
      step_prov(torch.zeros((1, 16, 128)), None)
    with self.assertRaisesRegex(RuntimeError, 'step index 7'):
      step_prov(torch.zeros((1, 16, 128)), None)
    with self.assertRaisesRegex(ValueError, 'unexpected token count 13'):
      step_prov(torch.zeros((1, 13, 128)), None)

    # Exception during stage still restores all patched attributes.
    out_dir = os.path.join(self.tmp, 'run_crash')
    ns, _ = _make_fake_upstream(clock=_FakeClock(), raise_in_stage=True)
    orig_noiser = ns.distilled.GaussianNoiser
    orig_loop = ns.distilled.euler_ancestral_denoising_loop
    orig_gpu_model = ns.diffusion_stage_mod.gpu_model
    code = bench_ltx25_torch.main(
        self._base_argv(out_dir, ['--num_warmup', '0', '--num_timed', '1']),
        backend_factory=self._make_factory(ns),
    )
    self.assertEqual(5, code)
    self.assertIs(orig_noiser, ns.distilled.GaussianNoiser)
    self.assertIs(orig_loop, ns.distilled.euler_ancestral_denoising_loop)
    self.assertIs(orig_gpu_model, ns.diffusion_stage_mod.gpu_model)

  def test_proxies_forward_calls_and_stage_scale_factors(self):
    rec = None
    self.assertEqual(
        7, bench_ltx25_torch.TimedCall(lambda x: x + 1, 'x', lambda: rec)(6)
    )
    dummy_vdec = types.SimpleNamespace(
        checkpoint_path='/models/vae.safetensors',
        diffvae_optimization='off',
        __call__=lambda: iter((1, 2)),
    )
    vdec_proxy = bench_ltx25_torch.TimedIterator(
        lambda: iter((1, 2)), 'x', lambda: rec
    )
    self.assertEqual([1, 2], list(vdec_proxy()))
    vdec_attr_proxy = bench_ltx25_torch.TimedIterator(
        dummy_vdec, 'x', lambda: rec
    )
    self.assertEqual('/models/vae.safetensors', vdec_attr_proxy.checkpoint_path)
    self.assertEqual('off', vdec_attr_proxy.diffvae_optimization)

    dummy_stage = types.SimpleNamespace(
        video_scale_factors=(8, 32, 32),
        supports_generated_keyframes=True,
        dtype=torch.bfloat16,
        device=torch.device('cpu'),
        quantization='fp8-cast',
    )
    stage_proxy = bench_ltx25_torch.TimedStage(
        dummy_stage, lambda: rec, lambda: None
    )
    self.assertEqual((8, 32, 32), stage_proxy.video_scale_factors)
    self.assertTrue(stage_proxy.supports_generated_keyframes)
    self.assertEqual(torch.bfloat16, stage_proxy.dtype)
    self.assertEqual(torch.device('cpu'), stage_proxy.device)
    self.assertEqual('fp8-cast', stage_proxy.quantization)

  def test_upstream_noise_and_two_stage_and_diffusion_vae(self):
    # --noise upstream patches no noise attribute.
    out_up = os.path.join(self.tmp, 'run_up')
    ns, state = _make_fake_upstream(clock=_FakeClock())
    code = bench_ltx25_torch.main(
        self._base_argv(
            out_up,
            ['--noise', 'upstream', '--num_warmup', '0', '--num_timed', '1'],
        ),
        backend_factory=self._make_factory(ns),
    )
    self.assertEqual(0, code)
    self.assertEqual([False], state['patch_check_inside_clip'])
    self.assertEqual(
        [{'has_custom_noise_fn': False}], state['ancestral_loop_kwargs']
    )
    res_up = result_mod.load_result(os.path.join(out_up, 'result.json'))
    self.assertEqual(
        ['E1', 'E3', 'E4', 'E5', 'E6'], res_up['config']['deviations']
    )

    # two_stage produces 11 steps and PIPELINE_NOT_ONE_STAGE violation.
    out_2s = os.path.join(self.tmp, 'run_2s')
    ns2, state2 = _make_fake_upstream(clock=_FakeClock())
    code2 = bench_ltx25_torch.main(
        self._base_argv(
            out_2s,
            [
                '--pipeline',
                'two_stage',
                '--noise',
                'upstream',
                '--spatial_upsampler',
                self.model_files['up.safetensors'],
                '--num_warmup',
                '2',
                '--num_timed',
                '5',
            ],
        ),
        backend_factory=self._make_factory(ns2),
    )
    self.assertEqual(0, code2)
    self.assertEqual(
        os.path.abspath(self.model_files['up.safetensors']),
        state2['init_calls'][0]['spatial_upsampler_path'],
    )
    res2 = result_mod.load_result(os.path.join(out_2s, 'result.json'))
    self.assertEqual(['E1', 'E4', 'E5', 'E6'], res2['config']['deviations'])
    self.assertIn('PIPELINE_NOT_ONE_STAGE', res2['summary']['violations'])
    self.assertEqual(11, len(res2['clips'][0]['denoise_step_ms']))
    self.assertIsNotNone(res2['clips'][0]['upscale_ms'])

    # Diffusion VAE adds warning + canonical+vae-rng contract; also verify
    # data-driven 48000 Hz stereo audio rate.
    out_dv = os.path.join(self.tmp, 'run_dv')
    ns3, _ = _make_fake_upstream(
        clock=_FakeClock(), diffusion_vae=True, audio_sample_rate=48000
    )
    code3 = bench_ltx25_torch.main(
        self._base_argv(out_dv, ['--num_warmup', '0', '--num_timed', '1']),
        backend_factory=self._make_factory(ns3),
    )
    self.assertEqual(0, code3)
    res3 = result_mod.load_result(os.path.join(out_dv, 'result.json'))
    self.assertEqual('canonical+vae-rng', res3['config']['noise_contract'])
    self.assertIn('DIFFUSION_VAE_NOISE_NOT_CANONICAL', res3['warnings'])
    self.assertEqual(48000, res3['clips'][0]['audio_sample_rate'])
    self.assertEqual(2, res3['clips'][0]['audio_channels'])
    wav_info3 = protocol.read_wav_info(
        os.path.join(out_dv, res3['clips'][0]['audio'])
    )
    self.assertEqual(
        (48000, 2, 2),
        (wav_info3.sample_rate, wav_info3.channels, wav_info3.sample_width),
    )

  def test_bad_upstream_outputs_fail_with_exit_5(self):
    # O2: upstream video shape, sample count, and sampling_rate are validated.
    cases: tuple[tuple[str, dict[str, Any], str], ...] = (
        ('wrong_frames', {'video_shape_override': (10, 64, 128)}, '10, 64'),
        ('wrong_hw', {'video_shape_override': (9, 64, 64)}, '64, 128'),
        ('zero_audio', {'audio_num_samples': 0}, '0 audio samples'),
        ('zero_rate', {'audio_sample_rate': 0}, 'sampling_rate'),
    )
    for label, kwargs, pattern in cases:
      with self.subTest(case=label):
        out_dir = os.path.join(self.tmp, f'bad_out_{label}')
        ns, _ = _make_fake_upstream(clock=_FakeClock(), **kwargs)
        code = bench_ltx25_torch.main(
            self._base_argv(out_dir, ['--num_warmup', '0', '--num_timed', '1']),
            backend_factory=self._make_factory(ns),
        )
        self.assertEqual(5, code)
        res = result_mod.load_result(os.path.join(out_dir, 'result.json'))
        self.assertEqual(result_mod.STATUS_FAILED, res['status'])
        self.assertEqual(result_mod.PHASE_GENERATE, res['error']['phase'])
        self.assertRegex(res['error']['message'], pattern)

  def test_rerun_prints_already_complete_and_result_line(self):
    # O4: rerun prints ALREADY_COMPLETE <out_dir> + RESULT line and exits 0.
    out_dir = os.path.join(self.tmp, 'run_rerun')
    ns, _ = _make_fake_upstream(clock=_FakeClock())
    argv = self._base_argv(out_dir, ['--num_warmup', '0', '--num_timed', '1'])
    self.assertEqual(
        0, bench_ltx25_torch.main(argv, backend_factory=self._make_factory(ns))
    )
    called = []

    def _never_called(args, plan, od):
      called.append((args, plan, od))
      raise AssertionError('backend must not start for ALREADY_COMPLETE')

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
      code2 = bench_ltx25_torch.main(argv, backend_factory=_never_called)
    self.assertEqual(0, code2)
    self.assertEqual([], called)
    res_path = os.path.join(out_dir, 'result.json')
    self.assertEqual(
        f'ALREADY_COMPLETE {out_dir}\nRESULT {res_path} status=ok exit=0\n',
        buf.getvalue(),
    )

  def test_u8_and_pcm16_conversions(self):
    frames = torch.tensor([[[[-0.5, 0.0, 0.5], [1.0, 1.5, 0.5 / 255.0]]]])
    u8 = bench_ltx25_torch.frames_to_u8(frames, torch)
    self.assertEqual(np.uint8, u8.dtype)
    self.assertEqual(0, int(u8[0, 0, 0, 0]))
    self.assertEqual(128, int(u8[0, 0, 0, 2]))
    self.assertEqual(255, int(u8[0, 0, 1, 1]))

    wav = torch.tensor([[-2.0, -1.0, 0.0, 1.0, 2.0]])
    _, pcm = bench_ltx25_torch.waveform_to_pcm16(wav)
    self.assertEqual([-32768, -32767, 0, 32767, 32767], pcm[0].tolist()[:5])

    # Non-finite values are sanitised for PCM16 without warnings while the
    # returned float array preserves non-finiteness for degenerate detection.
    nf = torch.tensor([[float('nan'), float('inf'), float('-inf'), 0.0]])
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter('always')
      arr_nf, pcm_nf = bench_ltx25_torch.waveform_to_pcm16(nf)
    self.assertEqual([], caught)
    self.assertEqual([0, 32767, -32767, 0], pcm_nf[0].tolist())
    self.assertFalse(bool(np.isfinite(arr_nf).all()))

  def test_quiet_nonzero_audio_succeeds_formal_with_warning(self):
    # Formal 2w+5t run where clip 0 and 2 have -70 dBFS audio and clip 4 has
    # -110 dBFS peak=0.0001 (~3 LSB PCM16) audio.
    self.assertEqual('QUIET_AUDIO', result_mod.WARNING_QUIET_AUDIO)
    out_dir = os.path.join(self.tmp, 'quiet_formal')
    ns, _ = _make_fake_upstream(
        clock=_FakeClock(),
        audio_sample_rate=48000,
        audio_num_samples=18000,
        quiet_audio_by_clip={0: '70db', 2: '70db', 4: '110db'},
    )
    code = bench_ltx25_torch.main(
        self._base_argv(out_dir, ['--num_warmup', '2', '--num_timed', '5']),
        backend_factory=self._make_factory(ns),
    )
    self.assertEqual(0, code)
    res = result_mod.load_result(os.path.join(out_dir, 'result.json'))
    self.assertEqual([], result_mod.validate(res))
    self.assertEqual(result_mod.STATUS_OK, res['status'])
    self.assertTrue(res['summary']['formal'])
    self.assertEqual([], res['summary']['violations'])
    # Literal 'QUIET_AUDIO' warning recorded once (deduplicated).
    self.assertEqual(1, res['warnings'].count('QUIET_AUDIO'))
    for idx, clip in enumerate(res['clips']):
      self.assertIs(False, clip['degenerate'])
      wav_path = os.path.join(out_dir, clip['audio'])
      self.assertEqual(_read_pcm16_wav_stats(wav_path), clip['audio_stats'])
      if idx in (0, 2, 4):
        self.assertIs(True, clip['quiet_audio'])
        self.assertGreater(clip['audio_stats']['peak'], 0.0)
        self.assertLess(clip['audio_stats']['rms_dbfs'], protocol.SILENCE_DBFS)
      else:
        self.assertIs(False, clip['quiet_audio'])
    # Clip 4 quantizes 0.0001 to 3 LSB -> exact PCM16 peak 3/32768.
    self.assertEqual(3.0 / 32768.0, res['clips'][4]['audio_stats']['peak'])
    self.assertLess(res['clips'][4]['audio_stats']['rms_dbfs'], -100.0)

    # 1-LSB quiet audio -> exit 0, quiet_audio=True, QUIET_AUDIO warning.
    out_1lsb = os.path.join(self.tmp, 'quiet_1lsb')
    ns_1lsb, _ = _make_fake_upstream(
        clock=_FakeClock(),
        audio_sample_rate=48000,
        audio_num_samples=2400,
        quiet_audio_by_clip={0: 'one_lsb'},
    )
    code_1 = bench_ltx25_torch.main(
        self._base_argv(out_1lsb, ['--num_warmup', '0', '--num_timed', '1']),
        backend_factory=self._make_factory(ns_1lsb),
    )
    self.assertEqual(0, code_1)
    res_1 = result_mod.load_result(os.path.join(out_1lsb, 'result.json'))
    self.assertIs(False, res_1['clips'][0]['degenerate'])
    self.assertIs(True, res_1['clips'][0]['quiet_audio'])
    self.assertEqual(1.0 / 32768.0, res_1['clips'][0]['audio_stats']['peak'])
    self.assertIn('QUIET_AUDIO', res_1['warnings'])
    wav_1lsb = os.path.join(out_1lsb, res_1['clips'][0]['audio'])
    self.assertEqual(
        _read_pcm16_wav_stats(wav_1lsb),
        res_1['clips'][0]['audio_stats'],
    )

    # Boundary: exact -60.0 dBFS is NOT quiet (< SILENCE_DBFS, not <=).
    out_60 = os.path.join(self.tmp, 'exact_minus60')
    ns_60, _ = _make_fake_upstream(
        clock=_FakeClock(),
        audio_sample_rate=48000,
        audio_num_samples=15625,
        quiet_audio_by_clip={0: 'exact60'},
    )
    code_60 = bench_ltx25_torch.main(
        self._base_argv(out_60, ['--num_warmup', '0', '--num_timed', '1']),
        backend_factory=self._make_factory(ns_60),
    )
    self.assertEqual(0, code_60)
    res_60 = result_mod.load_result(os.path.join(out_60, 'result.json'))
    self.assertEqual(-60.0, res_60['clips'][0]['audio_stats']['rms_dbfs'])
    self.assertIs(False, res_60['clips'][0]['quiet_audio'])
    self.assertNotIn('QUIET_AUDIO', res_60['warnings'])

  def test_degenerate_init_failure_preflight_usage_and_dry_run(self):
    # Degenerate flat video -> exit 5.
    out_flat = os.path.join(self.tmp, 'flat')
    ns_flat, _ = _make_fake_upstream(clock=_FakeClock(), flat_video=True)
    code = bench_ltx25_torch.main(
        self._base_argv(out_flat, ['--num_warmup', '0', '--num_timed', '1']),
        backend_factory=self._make_factory(ns_flat),
    )
    self.assertEqual(5, code)

    # Non-finite video -> exit 5.
    out_nfv = os.path.join(self.tmp, 'nonfinite_video')
    ns_nfv, _ = _make_fake_upstream(clock=_FakeClock(), nonfinite_video=True)
    code = bench_ltx25_torch.main(
        self._base_argv(out_nfv, ['--num_warmup', '0', '--num_timed', '1']),
        backend_factory=self._make_factory(ns_nfv),
    )
    self.assertEqual(5, code)
    res_nfv = result_mod.load_result(os.path.join(out_nfv, 'result.json'))
    self.assertTrue(res_nfv['clips'][0]['degenerate'])
    self.assertFalse(res_nfv['clips'][0]['pixel_stats']['finite'])

    # Strictly all-zero audio (peak == 0.0) -> exit 5.
    out_sil = os.path.join(self.tmp, 'silent')
    ns_sil, _ = _make_fake_upstream(clock=_FakeClock(), silent_audio=True)
    code = bench_ltx25_torch.main(
        self._base_argv(out_sil, ['--num_warmup', '0', '--num_timed', '1']),
        backend_factory=self._make_factory(ns_sil),
    )
    self.assertEqual(5, code)
    res_sil = result_mod.load_result(os.path.join(out_sil, 'result.json'))
    self.assertTrue(res_sil['clips'][0]['degenerate'])
    self.assertIs(False, res_sil['clips'][0]['quiet_audio'])
    self.assertEqual(0.0, res_sil['clips'][0]['audio_stats']['peak'])

    # Non-finite audio (all-NaN AND partly NaN / +Inf inside loud tone) -> 5.
    nf_cases: tuple[tuple[str, dict[str, Any]], ...] = (
        ('all_nan', {'nonfinite_audio': True}),
        ('partial_nan', {'quiet_audio_by_clip': {0: 'partial_nan'}}),
        ('partial_inf', {'quiet_audio_by_clip': {0: 'partial_inf'}}),
    )
    for tag, kw in nf_cases:
      with self.subTest(nonfinite_case=tag):
        out_nfa = os.path.join(self.tmp, f'nonfinite_audio_{tag}')
        ns_nfa, _ = _make_fake_upstream(clock=_FakeClock(), **kw)
        code = bench_ltx25_torch.main(
            self._base_argv(out_nfa, ['--num_warmup', '0', '--num_timed', '1']),
            backend_factory=self._make_factory(ns_nfa),
        )
        self.assertEqual(5, code)
        res_nfa = result_mod.load_result(os.path.join(out_nfa, 'result.json'))
        self.assertTrue(res_nfa['clips'][0]['degenerate'])
        self.assertIs(False, res_nfa['clips'][0]['quiet_audio'])
        self.assertFalse(res_nfa['clips'][0]['audio_stats']['finite'])
        if tag != 'all_nan':
          self.assertGreater(res_nfa['clips'][0]['audio_stats']['peak'], 0.0)

    # Sub-LSB float audio (1e-5) quantizes to all-zero PCM16 WAV -> exit 5.
    out_sub = os.path.join(self.tmp, 'sub_lsb')
    ns_sub, _ = _make_fake_upstream(
        clock=_FakeClock(), quiet_audio_by_clip={0: 'sub_lsb'}
    )
    code = bench_ltx25_torch.main(
        self._base_argv(out_sub, ['--num_warmup', '0', '--num_timed', '1']),
        backend_factory=self._make_factory(ns_sub),
    )
    self.assertEqual(5, code)
    res_sub = result_mod.load_result(os.path.join(out_sub, 'result.json'))
    self.assertTrue(res_sub['clips'][0]['degenerate'])
    self.assertIs(False, res_sub['clips'][0]['quiet_audio'])
    self.assertNotIn('QUIET_AUDIO', res_sub['warnings'])
    self.assertEqual(0.0, res_sub['clips'][0]['audio_stats']['peak'])
    wav_sub = os.path.join(out_sub, res_sub['clips'][0]['audio'])
    self.assertEqual(
        _read_pcm16_wav_stats(wav_sub),
        res_sub['clips'][0]['audio_stats'],
    )

    # Init failure -> exit 4.
    out_init = os.path.join(self.tmp, 'init_fail')
    ns_init, _ = _make_fake_upstream(clock=_FakeClock(), raise_in_init=True)
    code = bench_ltx25_torch.main(
        self._base_argv(out_init, ['--num_warmup', '0', '--num_timed', '1']),
        backend_factory=self._make_factory(ns_init),
    )
    self.assertEqual(4, code)

    # Preflight: unpinned upstream without --allow_unpinned_upstream -> exit 3.
    argv_unpinned = [
        x
        for x in self._base_argv(os.path.join(self.tmp, 'unpin'))
        if x != '--allow_unpinned_upstream'
    ]
    self.assertEqual(3, bench_ltx25_torch.main(argv_unpinned))

    # Preflight: missing model file -> exit 3.
    bad_argv = list(self._base_argv(os.path.join(self.tmp, 'miss')))
    bad_argv[bad_argv.index('--transformer') + 1] = os.path.join(
        self.tmp, 'no.safetensors'
    )
    self.assertEqual(3, bench_ltx25_torch.main(bad_argv))

    # Preflight: tampered canonical input -> exit 3 naming file & sha256.
    tampered_inputs = os.path.join(self.tmp, 'tampered_inputs')
    shutil.copytree(self.inputs_dir, tampered_inputs)
    step_path = os.path.join(tampered_inputs, protocol.VIDEO_STEP_NOISE_FILE)
    with open(step_path, 'r+b') as f:
      f.seek(os.path.getsize(step_path) - 1)
      b = f.read(1)
      f.seek(-1, os.SEEK_CUR)
      f.write(bytes([b[0] ^ 0xFF]))
    out_tamp = os.path.join(self.tmp, 'tampered_run')
    tamp_argv = list(self._base_argv(out_tamp))
    tamp_argv[tamp_argv.index('--inputs_dir') + 1] = tampered_inputs
    tamp_err = io.StringIO()
    with contextlib.redirect_stderr(tamp_err):
      self.assertEqual(3, bench_ltx25_torch.main(tamp_argv))
    self.assertFalse(os.path.exists(out_tamp))
    self.assertRegex(tamp_err.getvalue(), 'video_step_noise_f32.npy.*sha256')

    # Preflight: manifest with NaN -> exit 3 cleanly (no crash on dry_run/run).
    nan_inputs = os.path.join(self.tmp, 'nan_manifest_inputs')
    shutil.copytree(self.inputs_dir, nan_inputs)
    mpath = os.path.join(nan_inputs, protocol.MANIFEST_NAME)
    with open(mpath, encoding='utf-8') as f:
      mobj = json.load(f)
    mobj['tools'] = {'bad': '__NAN__'}
    with open(mpath, 'w', encoding='utf-8') as f:
      f.write(json.dumps(mobj).replace('"__NAN__"', 'NaN'))
    for extra_flags in ([], ['--dry_run']):
      out_nan = os.path.join(self.tmp, f'nan_run_{len(extra_flags)}')
      nan_argv = list(self._base_argv(out_nan, extra_flags))
      nan_argv[nan_argv.index('--inputs_dir') + 1] = nan_inputs
      nan_err = io.StringIO()
      with contextlib.redirect_stderr(nan_err):
        self.assertEqual(3, bench_ltx25_torch.main(nan_argv))
      self.assertFalse(os.path.exists(out_nan))
      self.assertIn('not valid JSON', nan_err.getvalue())

    # Usage errors -> exit 2.
    for extra in (
        ['--steps', '4'],
        ['--pipeline', 'two_stage', '--noise', 'upstream'],
        [
            '--pipeline',
            'two_stage',
            '--spatial_upsampler',
            self.model_files['up.safetensors'],
        ],
        ['--compile'],
    ):
      with self.subTest(usage_extra=extra):
        self.assertEqual(
            2,
            bench_ltx25_torch.main(
                self._base_argv(os.path.join(self.tmp, 'u'), extra)
            ),
        )

    # Dry run: prints JSON, creates nothing, does NOT import torch!
    out_dry = os.path.join(self.tmp, 'dry_not_created')

    class _BlockTorchImport:

      def find_spec(self, fullname, path, target=None):
        del path, target
        if fullname == 'torch' or fullname.startswith('torch.'):
          raise AssertionError('dry_run must not import torch')
        return None

    saved_torch = sys.modules.pop('torch', None)
    blocker = _BlockTorchImport()
    sys.meta_path.insert(0, blocker)
    buf = io.StringIO()
    try:
      with contextlib.redirect_stdout(buf):
        code = bench_ltx25_torch.main(self._base_argv(out_dry, ['--dry_run']))
    finally:
      sys.meta_path.remove(blocker)
      if saved_torch is not None:
        sys.modules['torch'] = saved_torch
    self.assertEqual(0, code)
    self.assertFalse(os.path.exists(out_dry))
    plan_json = json.loads(buf.getvalue())
    self.assertEqual('one_stage', plan_json['config']['pipeline'])
    self.assertEqual(8, plan_json['config']['steps'])
    self.assertEqual(7, len(plan_json['schedule']))
    self.assertIn('UPSTREAM_UNPINNED', plan_json['warnings'])

  def test_requirements_file_format(self):
    req_path = os.path.join(_PACKAGE_DIR, 'requirements_ltx25.txt')
    pinned = re.compile(r'^[A-Za-z0-9_.-]+==[^ #]+$')
    to_freeze = re.compile(
        r'^[A-Za-z0-9_.-]+(?:[<>=!~][^ #]*)?  # pin from lab freeze$'
    )
    non_empty = []
    with open(req_path, encoding='utf-8') as f:
      for raw in f:
        line = raw.strip()
        if not line or line.startswith('#'):
          continue
        non_empty.append(line)
        self.assertTrue(
            pinned.match(line) or to_freeze.match(line),
            f'invalid requirement line: {line!r}',
        )
    self.assertIn('transformers==5.14.1', non_empty)
    self.assertIn('torch==2.14.1+cu126', non_empty)


if __name__ == '__main__':
  unittest.main()
