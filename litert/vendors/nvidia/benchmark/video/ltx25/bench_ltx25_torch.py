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
"""PyTorch eager baseline driver for the LTX-2.5 benchmark.

Drives upstream Lightricks/LTX-2 (`ltx-pipelines` / `ltx-core`) directly from
`--ltx_dir` (verified by sha256 pin) with per-stage timing, load/exec/unload
lifetime splitting, canonical float32 token-layout noise injection, and
PNG + PCM16 WAV clip output matching the LiteRT runner layout.

`--help` and `--dry_run` use the standard library only (neither torch nor NumPy
is imported).

Exit status: 0 success, 1 internal error, 2 usage, 3 preflight failure,
4 backend init failure, 5 failure while generating.
"""

import argparse
from collections.abc import Callable, Iterator, Mapping, Sequence
import contextlib
import dataclasses
import hashlib
import importlib
import json
import logging
import math
import os
import socket
import struct
import sys
import time
import types
from typing import Any
import wave
import zlib

from litert.vendors.nvidia.benchmark.video.ltx25 import protocol
from litert.vendors.nvidia.benchmark.video.ltx25 import result as result_mod
from litert.vendors.nvidia.benchmark.video.ltx25 import run as run_mod
from litert.vendors.nvidia.benchmark.video.ltx25 import timing
from litert.vendors.nvidia.benchmark.video.ltx25 import vram as vram_mod

UPSTREAM_COMMIT = 'c3a7efb18256cba2d76cc32f5b47811d7c9ad642'
UPSTREAM_FILES_SHA256: Mapping[str, str] = types.MappingProxyType({
    'packages/ltx-pipelines/src/ltx_pipelines/distilled.py': (
        '77f4cbd16186278abbdf62cdce4b10037b8681cce3d3c5a285cd0b0e83aa4add'
    ),
    'packages/ltx-pipelines/src/ltx_pipelines/utils/constants.py': (
        'cf319487a700c11f6e80eb2d756f742e71470a8f7cc0ac57831a63cccf86fbbd'
    ),
    'packages/ltx-pipelines/src/ltx_pipelines/utils/samplers.py': (
        'd901fcf9681e4435328d0cc14d52af9ecfc6f8485782a7017b01b4688fb7a79a'
    ),
    (
        'packages/ltx-pipelines/src/ltx_pipelines/'
        'utils/blocks/diffusion_stage.py'
    ): (
        'fa44890ae7e007503d71c2a4f302bcc9c3a1bc003de83954f8b525b29b3b5db1'
    ),
    'packages/ltx-pipelines/src/ltx_pipelines/utils/blocks/prompt_encoder.py': (
        'f2303dde0dfc4585b33ffd93208c691e2be38bf904968ed62c5589a1d6541da8'
    ),
    'packages/ltx-pipelines/src/ltx_pipelines/chunks/operators.py': (
        '95356c51e691a1e774c4eee40af8160229b3054fbeaaa1e9f7590553e908e361'
    ),
    'packages/ltx-core/src/ltx_core/components/noisers.py': (
        'f23736b462c365c8201935fef556d5bc73effd5bb8bd621323b900f1df10b562'
    ),
    'packages/ltx-core/src/ltx_core/components/patchifiers.py': (
        '9618d6adac114b8b21a91c53a582ae19ab944813b25c88ffc11a1aa7e0239e0a'
    ),
    'packages/ltx-core/src/ltx_core/types.py': (
        'b038620f6c9262325139165befcc2e33d497b8157a6f3031d228802b8b6db2f5'
    ),
})

WARNING_UPSTREAM_UNPINNED = 'UPSTREAM_UNPINNED'
WARNING_DIFFUSION_VAE_NOISE_NOT_CANONICAL = 'DIFFUSION_VAE_NOISE_NOT_CANONICAL'
WARNING_QUIET_AUDIO = result_mod.WARNING_QUIET_AUDIO

_TRACKED_PACKAGES = (
    'torch',
    'torchvision',
    'torchaudio',
    'transformers',
    'accelerate',
    'safetensors',
    'einops',
    'numpy',
    'scipy',
    'pillow',
    'colour-science',
    'av',
    'openimageio',
    'cloudpickle',
    'tqdm',
)
_MS_PER_S = 1000.0
_PCM16_SCALE = 32768.0
_SILENCE_RMS_FLOOR = 1e-12


class PreflightError(Exception):
  """An input, model file, or upstream pin check failed before backend init."""


class BackendInitError(Exception):
  """The PyTorch/upstream backend failed during initialization."""


class DegenerateOutputError(Exception):
  """A generated clip had flat video frames or silent/non-finite audio."""


def verify_upstream_pin(
    ltx_dir: str, allow_unpinned: bool = False
) -> tuple[dict[str, Any], list[str]]:
  """Checks the pinned upstream LTX-2 source files under `ltx_dir`."""
  abs_dir = os.path.abspath(ltx_dir)
  if not os.path.isdir(abs_dir):
    raise PreflightError(f'{abs_dir}: --ltx_dir is not an existing directory')
  digests: dict[str, str] = {}
  mismatches: list[str] = []
  for rel_path, expected_sha in UPSTREAM_FILES_SHA256.items():
    full_path = os.path.join(abs_dir, rel_path)
    if not os.path.isfile(full_path):
      raise PreflightError(
          f'{full_path}: required upstream file missing ({rel_path})'
      )
    actual_sha = protocol.sha256_file(full_path)
    digests[rel_path] = actual_sha
    if actual_sha != expected_sha:
      mismatches.append(
          f'{rel_path}: sha256 {actual_sha} != pinned {expected_sha}'
      )
  warnings: list[str] = []
  if mismatches:
    if not allow_unpinned:
      raise PreflightError(
          'upstream checkout differs from pinned commit'
          f' {UPSTREAM_COMMIT}: ' + '; '.join(mismatches)
      )
    warnings.append(WARNING_UPSTREAM_UNPINNED)
  record = {
      'dir': abs_dir,
      'expected_commit': UPSTREAM_COMMIT,
      'pinned': not mismatches,
      'files': digests,
  }
  return record, warnings


def load_upstream(ltx_dir: str) -> types.SimpleNamespace:
  """Imports the required upstream LTX-2 modules and symbols from `ltx_dir`."""
  abs_dir = os.path.abspath(ltx_dir)
  core_src = os.path.join(abs_dir, 'packages', 'ltx-core', 'src')
  pipe_src = os.path.join(abs_dir, 'packages', 'ltx-pipelines', 'src')
  for src_dir in (pipe_src, core_src):
    if src_dir not in sys.path:
      sys.path.insert(0, src_dir)

  reg_mod = importlib.import_module('ltx_core.loader.registry')
  comp_mod = importlib.import_module('ltx_core.model.transformer.compiling')
  vvae_mod = importlib.import_module('ltx_core.model.video_vae')
  core_types = importlib.import_module('ltx_core.types')
  distilled = importlib.import_module('ltx_pipelines.distilled')
  chunks_mod = importlib.import_module('ltx_pipelines.chunks')
  blocks_mod = importlib.import_module('ltx_pipelines.utils.blocks')
  audio_decoder_mod = importlib.import_module(
      'ltx_pipelines.utils.blocks.audio_decoder'
  )
  diffusion_stage_mod = importlib.import_module(
      'ltx_pipelines.utils.blocks.diffusion_stage'
  )
  prompt_encoder_mod = importlib.import_module(
      'ltx_pipelines.utils.blocks.prompt_encoder'
  )
  video_decoder_mod = importlib.import_module(
      'ltx_pipelines.utils.blocks.video_decoder'
  )
  video_upsampler_mod = importlib.import_module(
      'ltx_pipelines.utils.blocks.video_upsampler'
  )
  constants_mod = importlib.import_module('ltx_pipelines.utils.constants')
  model_paths_mod = importlib.import_module('ltx_pipelines.utils.model_paths')
  quant_mod = importlib.import_module(
      'ltx_pipelines.utils.quantization_factory'
  )
  samplers_mod = importlib.import_module('ltx_pipelines.utils.samplers')
  pipe_types = importlib.import_module('ltx_pipelines.utils.types')

  return types.SimpleNamespace(
      distilled=distilled,
      prompt_encoder_mod=prompt_encoder_mod,
      diffusion_stage_mod=diffusion_stage_mod,
      video_decoder_mod=video_decoder_mod,
      audio_decoder_mod=audio_decoder_mod,
      video_upsampler_mod=video_upsampler_mod,
      DistilledPipeline=distilled.DistilledPipeline,
      ModelPaths=model_paths_mod.ModelPaths,
      OffloadMode=pipe_types.OffloadMode,
      PromptEncoder=blocks_mod.PromptEncoder,
      QuantizationKind=quant_mod.QuantizationKind,
      CompilationConfig=comp_mod.CompilationConfig,
      ModelRegistry=reg_mod.ModelRegistry,
      VideoPixelShape=core_types.VideoPixelShape,
      VideoAudio=pipe_types.VideoAudio,
      AUTO_TILING=vvae_mod.AUTO_TILING,
      generate_uniform_chunks=chunks_mod.generate_uniform_chunks,
      denoise_chunks=chunks_mod.denoise_chunks,
      decode_chunks=chunks_mod.decode_chunks,
      pipeline_output_from_chunks=chunks_mod.pipeline_output_from_chunks,
      euler_denoising_loop=samplers_mod.euler_denoising_loop,
      DISTILLED_SIGMAS=constants_mod.DISTILLED_SIGMAS,
      ANCESTRAL_NOISE_SEED_OFFSET=distilled.ANCESTRAL_NOISE_SEED_OFFSET,
      is_diffusion_video_vae=vvae_mod.is_diffusion_video_vae,
  )


# ---------------------------------------------------------------------------
# E1 & E5: Timing proxies and model-lifetime wrappers
# ---------------------------------------------------------------------------


class TimedCall:
  """Proxy wrapping a callable pipeline block with recorder block borders."""

  def __init__(
      self,
      wrapped: Any,
      name: str,
      get_recorder: Callable[[], timing.StageRecorder | None],
  ):
    """Initializes the proxy.

    Args:
      wrapped: Pipeline block that the proxy calls.
      name: Name of the block in the recorder.
      get_recorder: Returns the recorder of the clip that is running, or None
        when no clip is being timed.
    """
    self._wrapped = wrapped
    self._name = name
    self._get_recorder = get_recorder

  def __call__(self, *args: Any, **kwargs: Any) -> Any:
    rec = self._get_recorder()
    if rec is None:
      return self._wrapped(*args, **kwargs)
    rec.block_begin(self._name)
    try:
      return self._wrapped(*args, **kwargs)
    finally:
      rec.block_end(self._name)


class TimedIterator:
  """Proxy wrapping an iterator block; closes the block on exhaustion."""

  def __init__(
      self,
      wrapped: Any,
      name: str,
      get_recorder: Callable[[], timing.StageRecorder | None],
  ):
    """Initializes the proxy.

    Args:
      wrapped: Pipeline block that the proxy calls.
      name: Name of the block in the recorder.
      get_recorder: Returns the recorder of the clip that is running, or None
        when no clip is being timed.
    """
    self._wrapped = wrapped
    self._name = name
    self._get_recorder = get_recorder

  def __call__(self, *args: Any, **kwargs: Any) -> Iterator[Any]:
    rec = self._get_recorder()
    if rec is None:
      return self._wrapped(*args, **kwargs)
    rec.block_begin(self._name)
    try:
      iterator = self._wrapped(*args, **kwargs)
    except BaseException:
      rec.block_end(self._name)
      raise

    def _iterate() -> Iterator[Any]:
      try:
        yield from iterator
      finally:
        rec.block_end(self._name)

    return _iterate()

  @property
  def checkpoint_path(self) -> Any:
    """The checkpoint path of the wrapped video decoder."""
    return self._wrapped.checkpoint_path

  @property
  def diffvae_optimization(self) -> Any:
    """The diffusion-VAE optimization mode of the wrapped video decoder."""
    return self._wrapped.diffvae_optimization


class TimedStage:
  """Proxy wrapping `DiffusionStage` to time passes, loops, and steps."""

  def __init__(
      self,
      wrapped: Any,
      get_recorder: Callable[[], timing.StageRecorder | None],
      default_loop: Callable[..., Any],
  ):
    """Initializes the proxy.

    Args:
      wrapped: Upstream `DiffusionStage` that the proxy calls.
      get_recorder: Returns the recorder of the clip that is running, or None
        when no clip is being timed.
      default_loop: Denoising loop to time when a call passes no `loop`.
    """
    self._wrapped = wrapped
    self._get_recorder = get_recorder
    self._default_loop = default_loop

  def __call__(self, *args: Any, **kwargs: Any) -> Any:
    rec = self._get_recorder()
    if rec is None:
      return self._wrapped(*args, **kwargs)

    call_args = list(args)
    call_kwargs = dict(kwargs)

    if 'denoiser' in call_kwargs:
      orig_denoiser = call_kwargs['denoiser']
      call_kwargs['denoiser'] = _wrap_denoiser(orig_denoiser, rec)
    elif call_args:
      orig_denoiser = call_args[0]
      call_args[0] = _wrap_denoiser(orig_denoiser, rec)

    orig_loop = call_kwargs.get('loop')
    if orig_loop is None:
      orig_loop = self._default_loop
    call_kwargs['loop'] = _wrap_loop(orig_loop, rec)

    rec.block_begin(timing.BLOCK_STAGE)
    try:
      return self._wrapped(*call_args, **call_kwargs)
    finally:
      rec.block_end(timing.BLOCK_STAGE)

  @property
  def video_scale_factors(self) -> Any:
    """The temporal and spatial scale factors of the wrapped stage."""
    return self._wrapped.video_scale_factors

  @property
  def supports_generated_keyframes(self) -> Any:
    """Whether the wrapped stage supports generated keyframes."""
    return self._wrapped.supports_generated_keyframes

  @property
  def dtype(self) -> Any:
    """The tensor dtype of the wrapped stage."""
    return self._wrapped.dtype

  @property
  def device(self) -> Any:
    """The execution device of the wrapped stage."""
    return self._wrapped.device

  @property
  def quantization(self) -> Any:
    """The quantization policy of the wrapped stage, if any."""
    return self._wrapped.quantization


def _wrap_denoiser(
    denoiser: Callable[..., Any], recorder: timing.StageRecorder
) -> Callable[..., Any]:
  def _timed_denoiser(*args: Any, **kwargs: Any) -> Any:
    recorder.denoise_step_begin()
    return denoiser(*args, **kwargs)

  return _timed_denoiser


def _wrap_loop(
    loop: Callable[..., Any], recorder: timing.StageRecorder
) -> Callable[..., Any]:
  def _timed_loop(*args: Any, **kwargs: Any) -> Any:
    recorder.denoise_loop_begin()
    try:
      return loop(*args, **kwargs)
    finally:
      recorder.denoise_loop_end()

  return _timed_loop


def timed_lifetime(
    original_ctx: Callable[..., Any],
    recorder: timing.StageRecorder,
) -> Callable[..., Any]:
  """Wraps `gpu_model` / `streaming_model` to mark load end and unload begin."""

  @contextlib.contextmanager
  def _wrapped(*args: Any, **kwargs: Any) -> Iterator[Any]:
    with original_ctx(*args, **kwargs) as model:
      recorder.lifetime_enter()
      try:
        yield model
      finally:
        recorder.lifetime_exit_begin()

  return _wrapped


@contextlib.contextmanager
def install_lifetime_wrappers(
    upstream: types.SimpleNamespace,
    recorder: timing.StageRecorder,
) -> Iterator[None]:
  """Installs E5 lifetime wrappers on upstream block modules and restores."""
  saved: list[tuple[Any, str, Any]] = []
  modules = (
      getattr(upstream, 'prompt_encoder_mod', None),
      getattr(upstream, 'diffusion_stage_mod', None),
      getattr(upstream, 'video_decoder_mod', None),
      getattr(upstream, 'audio_decoder_mod', None),
      getattr(upstream, 'video_upsampler_mod', None),
  )
  try:
    for mod in modules:
      if mod is None:
        continue
      for attr in ('gpu_model', 'streaming_model'):
        if hasattr(mod, attr):
          orig = getattr(mod, attr)
          saved.append((mod, attr, orig))
          setattr(mod, attr, timed_lifetime(orig, recorder))
    yield
  finally:
    for mod, attr, orig in reversed(saved):
      setattr(mod, attr, orig)


# ---------------------------------------------------------------------------
# E2: Canonical noise providers and context manager
# ---------------------------------------------------------------------------


def make_canonical_noiser_cls(
    video_init: Any,
    audio_init: Any,
    torch_mod: Any,
) -> type[Any]:
  """Builds a `GaussianNoiser` replacement serving canonical start noise."""
  tv = int(video_init.shape[0])
  ta = int(audio_init.shape[0])

  class CanonicalGaussianNoiser:
    """Drop-in replacement for upstream `GaussianNoiser` using file noise."""

    def __init__(self, generator: Any):
      self.generator = generator
      self._used: set[str] = set()

    def __call__(self, latent_state: Any, noise_scale: float = 1.0) -> Any:
      n_tokens = int(latent_state.latent.shape[1])
      if n_tokens == tv:
        modality = 'video'
        source = video_init
      elif n_tokens == ta:
        modality = 'audio'
        source = audio_init
      else:
        raise ValueError(
            f'CanonicalGaussianNoiser: unexpected token count {n_tokens}'
            f' (expected video={tv} or audio={ta})'
        )
      if modality in self._used:
        raise RuntimeError(
            f'CanonicalGaussianNoiser: duplicate start noise request for'
            f' {modality}'
        )
      self._used.add(modality)
      noise = source.unsqueeze(0).to(
          device=latent_state.latent.device, dtype=torch_mod.float32
      )
      latent = torch_mod.lerp(
          latent_state.latent.float(), noise, noise_scale
      )
      latent = torch_mod.lerp(
          latent_state.clean_latent.float(),
          latent,
          latent_state.denoise_mask.tensor,
      )
      return dataclasses.replace(
          latent_state, latent=latent.to(latent_state.latent.dtype)
      )

  return CanonicalGaussianNoiser


class CanonicalStepNoiseProvider:
  """`new_noise_fn` returning canonical float32 step noise slices `[0..6]`."""

  def __init__(self, video_steps: Any, audio_steps: Any, torch_mod: Any):
    """Initializes the provider for one clip.

    Args:
      video_steps: Canonical step noise of the video tokens, indexed by step
        and then by token.
      audio_steps: Canonical step noise of the audio tokens, indexed by step
        and then by token.
      torch_mod: The imported `torch` module.
    """
    self._video_steps = video_steps
    self._audio_steps = audio_steps
    self._torch = torch_mod
    self._tv = int(video_steps.shape[1])
    self._ta = int(audio_steps.shape[1])
    self._max_video_steps = int(video_steps.shape[0])
    self._max_audio_steps = int(audio_steps.shape[0])
    self._counts = {'video': 0, 'audio': 0}

  def __call__(self, x: Any, generator: Any) -> Any:
    del generator
    n_tokens = int(x.shape[1])
    if n_tokens == self._tv:
      modality = 'video'
      table = self._video_steps
      limit = self._max_video_steps
    elif n_tokens == self._ta:
      modality = 'audio'
      table = self._audio_steps
      limit = self._max_audio_steps
    else:
      raise ValueError(
          f'CanonicalStepNoiseProvider: unexpected token count {n_tokens}'
          f' (expected video={self._tv} or audio={self._ta})'
      )
    step_idx = self._counts[modality]
    if step_idx >= limit:
      raise RuntimeError(
          f'CanonicalStepNoiseProvider: step index {step_idx} >= {limit} for'
          f' {modality}'
      )
    self._counts[modality] = step_idx + 1
    return table[step_idx].unsqueeze(0).to(
        device=x.device, dtype=self._torch.float32
    )


@contextlib.contextmanager
def install_canonical_noise(
    upstream: types.SimpleNamespace,
    video_init: Any,
    audio_init: Any,
    video_steps: Any,
    audio_steps: Any,
    torch_mod: Any,
) -> Iterator[None]:
  """Installs E2 canonical start and step noise on `upstream.distilled`."""
  distilled_mod = upstream.distilled
  orig_noiser = distilled_mod.GaussianNoiser
  orig_loop = distilled_mod.euler_ancestral_denoising_loop
  step_provider = CanonicalStepNoiseProvider(
      video_steps, audio_steps, torch_mod
  )

  def _patched_ancestral_loop(*args: Any, **kwargs: Any) -> Any:
    kwargs['new_noise_fn'] = step_provider
    return orig_loop(*args, **kwargs)

  distilled_mod.GaussianNoiser = make_canonical_noiser_cls(
      video_init, audio_init, torch_mod
  )
  distilled_mod.euler_ancestral_denoising_loop = _patched_ancestral_loop
  try:
    yield
  finally:
    distilled_mod.GaussianNoiser = orig_noiser
    distilled_mod.euler_ancestral_denoising_loop = orig_loop


# ---------------------------------------------------------------------------
# E3 & E6: Pipeline execution and output writing
# ---------------------------------------------------------------------------


def run_one_stage_clip(
    pipeline: Any,
    upstream: types.SimpleNamespace,
    prompt: str,
    seed: int,
    profile: protocol.Profile,
    torch_mod: Any,
) -> Any:
  """Executes E3 one-stage distilled generation from upstream functions."""
  # The baseline must run the upstream pipeline's own preparation so it
  # measures upstream and not a copy of it (`verify_upstream_pin` guards it).
  ctx = pipeline._prepare_run(  # pylint: disable=protected-access
      prompt=prompt,
      seed=seed,
      height=profile.height,
      width=profile.width,
      frame_rate=profile.fps,
      images=[],
      color_space=None,
      num_frames=profile.frames,
      vae_dtype=None,
      tiling_config=upstream.AUTO_TILING,
      enhance_prompt=False,
      enhance_static_cache=False,
      generated_keyframes=0,
      decode_with_keyframes=False,
      chunk_config=None,
  )
  target = upstream.VideoPixelShape(
      batch=1,
      frames=ctx.num_frames,
      height=profile.height,
      width=profile.width,
      fps=profile.fps,
  )
  chunks = upstream.generate_uniform_chunks(
      target=target,
      context=upstream.VideoAudio(
          video=ctx.video_context, audio=ctx.audio_context
      ),
      device=pipeline.device,
      dtype=ctx.dtype,
      config=ctx.chunk_config,
      video_scale_factors=pipeline.stage.video_scale_factors,
      # The baseline must run upstream's own conditioning helper so it
      # measures upstream and not a copy of it (`verify_upstream_pin` guards).
      make_video_conditionings=pipeline._video_conditionings(  # pylint: disable=protected-access
          ctx.images, ctx.num_frames
      ),
      generated_keyframes=0,
  )
  sigmas = upstream.DISTILLED_SIGMAS.to(
      dtype=torch_mod.float32, device=pipeline.device
  )
  base = upstream.denoise_chunks(
      chunks,
      pipeline.stage,
      sigmas=sigmas,
      noiser=ctx.noiser,
      fps=profile.fps,
      noise_scale=1.0,
      # The baseline must run upstream's own sampler kwargs helper so it
      # measures upstream and not a copy of it (`verify_upstream_pin` guards).
      **pipeline._sampler_kwargs(seed, upstream.ANCESTRAL_NOISE_SEED_OFFSET),  # pylint: disable=protected-access
  )
  decoded = upstream.decode_chunks(
      base,
      pipeline.video_decoder,
      pipeline.audio_decoder,
      fps=profile.fps,
      tiling_config=ctx.tiling_config,
      generator=ctx.generator,
      dtype=ctx.vae_dtype,
      keyframes=False,
  )
  return upstream.pipeline_output_from_chunks(
      decoded, num_frames=ctx.num_frames, tiling_config=ctx.tiling_config
  )


def frames_to_u8(frames: Any, torch_mod: Any) -> Any:
  """Converts float frames in `[0, 1]` to `[F, H, W, 3]` uint8 on host."""
  return (
      (frames.detach().float().clamp(0.0, 1.0) * 255.0)
      .round()
      .to(torch_mod.uint8)
      .cpu()
      .numpy()
  )


def waveform_to_pcm16(waveform: Any) -> tuple[Any, Any]:
  """Converts a torch waveform to float32 `[C, S]` and `<i2` PCM16 `[C, S]`."""
  np = importlib.import_module('numpy')

  arr = waveform.detach().float().cpu().numpy()
  if arr.ndim == 1:
    arr = arr[np.newaxis, :]
  elif arr.ndim == 3:
    arr = arr[0]
  if arr.ndim != 2:
    raise ValueError(f'expected 1D/2D/3D audio waveform, got shape {arr.shape}')
  safe = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
  pcm = np.clip(np.rint(safe * 32767.0), -32768, 32767).astype('<i2')
  return arr, pcm


def compute_pixel_stats(frames_f32: Any, frames_u8: Any) -> dict[str, Any]:
  """Computes pixel statistics over `[F, H, W, 3]` uint8 frames."""
  np = importlib.import_module('numpy')

  finite = bool(frames_f32.detach().isfinite().all().item())
  arr = frames_u8.astype(np.float64)
  return {
      'mean': float(np.mean(arr)),
      'std': float(np.std(arr)),
      'min': int(np.min(frames_u8)),
      'max': int(np.max(frames_u8)),
      'finite': finite,
  }


def compute_audio_stats(
    waveform_f32: Any, pcm16: Any | None = None
) -> dict[str, Any]:
  """Computes finite (from float) and peak/RMS dBFS (from PCM16 `[C, S]`).

  Args:
    waveform_f32: Float32 audio waveform array of shape `[C, S]`.
    pcm16: Pre-quantized int16 PCM array of shape `[C, S]`. None quantizes
      `waveform_f32` to PCM16 on the fly.

  Returns:
    A dict with `rms_dbfs`, `peak`, and `finite` entries.
  """
  np = importlib.import_module('numpy')

  finite = bool(np.isfinite(waveform_f32).all())
  if pcm16 is None:
    safe = np.nan_to_num(waveform_f32, nan=0.0, posinf=1.0, neginf=-1.0)
    pcm16 = np.clip(np.rint(safe * 32767.0), -32768, 32767).astype('<i2')
  if pcm16.size == 0:
    return {'rms_dbfs': -240.0, 'peak': 0.0, 'finite': finite}
  samples = pcm16.astype(np.int64)
  peak_int = int(np.max(np.abs(samples)))
  rms = math.sqrt(float(np.mean(samples * samples))) / _PCM16_SCALE
  rms_dbfs = 20.0 * math.log10(max(rms, _SILENCE_RMS_FLOOR))
  peak = peak_int / _PCM16_SCALE
  return {'rms_dbfs': rms_dbfs, 'peak': peak, 'finite': finite}


def write_clip_outputs(
    out_dir: str,
    clip_index: int,
    frames_u8: Any,
    pcm16: Any,
    sample_rate: int,
) -> dict[str, Any]:
  """Writes `outputs/clip_<iii>/frame_%05d.png` and `audio.wav` with sha256s."""
  rel_video_dir = os.path.join(result_mod.OUTPUTS_DIR, f'clip_{clip_index:03d}')
  abs_video_dir = os.path.join(out_dir, rel_video_dir)
  os.makedirs(abs_video_dir, exist_ok=True)

  try:
    image_mod = importlib.import_module('PIL.Image')
  except ImportError:
    image_mod = None

  num_frames = int(frames_u8.shape[0])
  digest_lines: list[str] = []
  for frame_idx in range(num_frames):
    fname = f'frame_{frame_idx:05d}.png'
    fpath = os.path.join(abs_video_dir, fname)
    frame = frames_u8[frame_idx]
    if image_mod is not None:
      image_mod.fromarray(frame, mode='RGB').save(fpath, format='PNG')
    else:
      _write_png_stdlib(fpath, frame)
    digest_lines.append(f'{fname} {protocol.sha256_file(fpath)}\n')

  video_sha256 = protocol.sha256_bytes(''.join(digest_lines).encode('utf-8'))

  channels = int(pcm16.shape[0])
  num_samples = int(pcm16.shape[1])
  rel_audio = os.path.join(rel_video_dir, 'audio.wav')
  abs_audio = os.path.join(out_dir, rel_audio)
  interleaved = pcm16.T.copy(order='C')
  with wave.open(abs_audio, 'wb') as wf:
    wf.setnchannels(channels)
    wf.setsampwidth(2)
    wf.setframerate(int(sample_rate))
    wf.writeframes(interleaved.tobytes())
  audio_sha256 = protocol.sha256_file(abs_audio)

  return {
      'video_dir': rel_video_dir,
      'video_frames': num_frames,
      'video_sha256': video_sha256,
      'audio': rel_audio,
      'audio_sha256': audio_sha256,
      'audio_sample_rate': int(sample_rate),
      'audio_channels': channels,
      'audio_samples': num_samples,
  }


def _write_png_stdlib(path: str, frame_u8: Any) -> None:
  """Minimal RGB8 PNG fallback when Pillow is unavailable."""
  height, width, _ = frame_u8.shape
  raw_bytes = frame_u8.tobytes()
  stride = width * 3
  rows = b''.join(
      b'\x00' + raw_bytes[y * stride : (y + 1) * stride] for y in range(height)
  )

  def chunk(kind: bytes, data: bytes) -> bytes:
    body = kind + data
    return (
        struct.pack('>I', len(data))
        + body
        + struct.pack('>I', zlib.crc32(body) & 0xFFFFFFFF)
    )

  ihdr = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
  with open(path, 'wb') as f:
    f.write(
        b'\x89PNG\r\n\x1a\n'
        + chunk(b'IHDR', ihdr)
        + chunk(b'IDAT', zlib.compress(rows))
        + chunk(b'IEND', b'')
    )


# ---------------------------------------------------------------------------
# Backend and driver plan
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ClipOutput:
  """Per-clip timings, output paths/digests and quality statistics.

  Attributes:
    timing: Stage timings of the clip.
    postprocess_ms: Milliseconds spent converting the output to 8-bit frames
      and PCM16 audio.
    write_ms: Milliseconds spent writing the frames and the audio file.
    video_dir: Directory of the PNG frames, relative to the run directory.
    video_frames: Number of frames written.
    video_sha256: sha256 over the names and sha256 digests of all frames.
    audio: Path of the WAV file, relative to the run directory.
    audio_sha256: sha256 of the WAV file.
    audio_sample_rate: Sampling rate of the audio in Hz.
    audio_channels: Number of audio channels.
    audio_samples: Number of audio samples per channel.
    pixel_stats: Statistics of the pixel values of the clip.
    audio_stats: Statistics of the audio samples of the clip.
    degenerate: Whether the statistics mark the clip as degenerate output.
    quiet_audio: Whether the clip has non-zero audio quieter than the silence
      threshold.
  """

  timing: timing.ClipTiming
  postprocess_ms: float
  write_ms: float
  video_dir: str
  video_frames: int
  video_sha256: str
  audio: str
  audio_sha256: str
  audio_sample_rate: int
  audio_channels: int
  audio_samples: int
  pixel_stats: dict[str, Any]
  audio_stats: dict[str, Any]
  degenerate: bool
  quiet_audio: bool = False


class TorchLtx25Backend:
  """Drives upstream LTX-2.5 in PyTorch with timing and canonical noise."""

  def __init__(
      self,
      args: argparse.Namespace,
      input_plan: run_mod.InputPlan,
      out_dir: str,
      upstream_loader: Callable[[str], types.SimpleNamespace] = load_upstream,
      clock: Callable[[], float] = time.perf_counter,
      device_override: Any = None,
  ):
    """Initializes the backend without loading anything.

    Args:
      args: Parsed command-line arguments of the driver.
      input_plan: Verified inputs of the run.
      out_dir: Run directory that receives the clip outputs.
      upstream_loader: Imports the upstream LTX-2 symbols from the checkout
        at the given path.
      clock: Returns the current time in seconds.
      device_override: torch device to run on. None selects the CUDA device
        `args.gpu_index` when CUDA is available, and the CPU otherwise.
    """
    self._args = args
    self._input_plan = input_plan
    self._out_dir = out_dir
    self._upstream_loader = upstream_loader
    self._clock = clock
    self._device_override = device_override

    self._torch: Any = None
    self._upstream: types.SimpleNamespace | None = None
    self._pipeline: Any = None
    self._active_recorder: timing.StageRecorder | None = None
    self._video_init: Any = None
    self._audio_init: Any = None
    self._video_step: Any = None
    self._audio_step: Any = None
    self._cuda_device = False
    self._peak_allocated_mib: float | None = None
    self._peak_reserved_mib: float | None = None

  def init(self) -> dict[str, Any]:
    """Loads upstream symbols, builds pipeline, installs timing proxies."""
    t0 = self._clock()
    try:
      np = importlib.import_module('numpy')
      torch = importlib.import_module('torch')

      self._torch = torch
      upstream = self._upstream_loader(self._args.ltx_dir)
      self._upstream = upstream
      t_import = self._clock()

      if self._device_override is not None:
        device = self._device_override
      elif torch.cuda.is_available():
        device = torch.device(f'cuda:{self._args.gpu_index}')
      else:
        device = torch.device('cpu')
      self._cuda_device = device.type == 'cuda'

      model_paths = upstream.ModelPaths.from_split(
          transformer_path=os.path.abspath(self._args.transformer),
          text_encoder_path=os.path.abspath(self._args.text_encoder),
          video_vae_path=os.path.abspath(self._args.video_vae),
          audio_vae_path=os.path.abspath(self._args.audio_vae),
      )
      if self._args.quantization == 'none':
        quant_policy = None
      else:
        quant_policy = upstream.QuantizationKind(
            self._args.quantization
        ).to_policy(checkpoint_path=model_paths.transformer())
      offload_mode = upstream.OffloadMode(self._args.offload)
      te_offload_mode = upstream.OffloadMode(self._args.text_encoder_offload)
      compilation_config = (
          upstream.CompilationConfig() if self._args.compile else None
      )
      upsampler_path = os.path.abspath(
          self._args.spatial_upsampler or self._args.video_vae
      )
      registry = upstream.ModelRegistry()

      pipeline = upstream.DistilledPipeline(
          model_paths=model_paths,
          spatial_upsampler_path=upsampler_path,
          loras=[],
          device=device,
          quantization=quant_policy,
          registry=registry,
          compilation_config=compilation_config,
          offload_mode=offload_mode,
      )
      # E4: text encoder gets its own offload mode while sharing the registry.
      pipeline.prompt_encoder = upstream.PromptEncoder(
          model_paths,
          pipeline.dtype,
          pipeline.device,
          registry=registry,
          offload_mode=te_offload_mode,
      )

      # E1: wrap pipeline block attributes with timing proxies.
      def get_rec() -> timing.StageRecorder | None:
        return self._active_recorder

      pipeline.prompt_encoder = TimedCall(
          pipeline.prompt_encoder, timing.BLOCK_PROMPT_ENCODER, get_rec
      )
      pipeline.stage = TimedStage(
          pipeline.stage, get_rec, upstream.euler_denoising_loop
      )
      pipeline.upsampler = TimedCall(
          pipeline.upsampler, timing.BLOCK_UPSAMPLER, get_rec
      )
      pipeline.video_decoder = TimedIterator(
          pipeline.video_decoder, timing.BLOCK_VIDEO_DECODER, get_rec
      )
      pipeline.audio_decoder = TimedCall(
          pipeline.audio_decoder, timing.BLOCK_AUDIO_DECODER, get_rec
      )
      self._pipeline = pipeline

      if self._args.noise == protocol.NOISE_CONTRACT_CANONICAL:
        self._video_init = torch.from_numpy(
            np.load(self._input_plan.video_init_noise).copy()
        )
        self._audio_init = torch.from_numpy(
            np.load(self._input_plan.audio_init_noise).copy()
        )
        self._video_step = torch.from_numpy(
            np.load(self._input_plan.video_step_noise).copy()
        )
        self._audio_step = torch.from_numpy(
            np.load(self._input_plan.audio_step_noise).copy()
        )

      is_diff_vae = bool(
          upstream.is_diffusion_video_vae(model_paths.video_vae())
      )
      t_load = self._clock()
    except Exception as e:
      raise BackendInitError(str(e)) from e

    warnings: list[str] = []
    noise_contract = self._args.noise
    if is_diff_vae and noise_contract == protocol.NOISE_CONTRACT_CANONICAL:
      noise_contract = protocol.NOISE_CONTRACT_CANONICAL_VAE_RNG
      warnings.append(WARNING_DIFFUSION_VAE_NOISE_NOT_CANONICAL)

    video_decoder_kind = 'diffusion' if is_diff_vae else 'conv'
    use_ancestral = bool(getattr(self._pipeline, 'use_ancestral_sampler', True))
    transformer_prec = (
        'bf16' if self._args.quantization == 'none' else self._args.quantization
    )
    transformer_accel = (
        'pytorch-compile' if self._args.compile else 'pytorch-eager'
    )
    return {
        'init': {
            'total_ms': (t_load - t0) * _MS_PER_S,
            'import_ms': (t_import - t0) * _MS_PER_S,
            'load_ms': (t_load - t_import) * _MS_PER_S,
            'compile_ms': 0.0 if self._args.compile else None,
            'other_ms': 0.0,
        },
        'noise_contract': noise_contract,
        'warnings': warnings,
        'precision': {
            'text_encoder': 'bf16',
            'transformer': transformer_prec,
            'upsampler': (
                'bf16' if self._args.pipeline == 'two_stage' else 'n/a'
            ),
            'video_vae': 'bf16',
            'audio_vae': 'bf16',
        },
        'accelerator': {
            'text_encoder': 'pytorch-eager',
            'transformer': transformer_accel,
            'upsampler': (
                'pytorch-eager' if self._args.pipeline == 'two_stage' else 'n/a'
            ),
            'video_vae': 'pytorch-eager',
            'audio_vae': 'pytorch-eager',
        },
        'settings': {
            'pipeline': self._args.pipeline,
            'quantization': self._args.quantization,
            'offload': self._args.offload,
            'text_encoder_offload': self._args.text_encoder_offload,
            'noise': self._args.noise,
            'compile': bool(self._args.compile),
            'use_ancestral_sampler': use_ancestral,
            'video_decoder_kind': video_decoder_kind,
        },
        'packages': {
            'torch': getattr(self._torch, '__version__', None),
        },
    }

  def _sync(self) -> None:
    if self._cuda_device:
      self._torch.cuda.synchronize(self._pipeline.device)

  def _record_cuda_peaks(self) -> tuple[float | None, float | None]:
    """Reads CUDA peak allocated and reserved MiB and updates run maxima."""
    if not self._cuda_device or self._torch is None or self._pipeline is None:
      return None, None
    mib = 1024.0 * 1024.0
    dev = self._pipeline.device
    alloc = float(self._torch.cuda.max_memory_allocated(dev)) / mib
    resv = float(self._torch.cuda.max_memory_reserved(dev)) / mib
    self._peak_allocated_mib = (
        alloc
        if self._peak_allocated_mib is None
        else max(self._peak_allocated_mib, alloc)
    )
    self._peak_reserved_mib = (
        resv
        if self._peak_reserved_mib is None
        else max(self._peak_reserved_mib, resv)
    )
    return alloc, resv

  def _reset_peak(self) -> None:
    if self._cuda_device:
      # Fold current peak into whole-run maxima before resetting for a stage.
      self._record_cuda_peaks()
      self._torch.cuda.reset_peak_memory_stats(self._pipeline.device)

  def _read_peak_mib(self) -> float | None:
    alloc, _ = self._record_cuda_peaks()
    return alloc

  def generate(self, request: protocol.ClipRequest) -> ClipOutput:
    """Generates one clip, records timings and writes PNG + WAV outputs."""
    assert self._pipeline is not None and self._upstream is not None
    torch = self._torch
    profile = self._input_plan.profile
    prompt = self._input_plan.prompts[request.prompt_index]

    recorder = timing.StageRecorder(
        steps=self._args.steps,
        clock=self._clock,
        sync=self._sync,
        reset_peak_fn=self._reset_peak if self._cuda_device else None,
        read_peak_mib_fn=self._read_peak_mib if self._cuda_device else None,
    )
    self._active_recorder = recorder
    try:
      recorder.begin()
      with contextlib.ExitStack() as stack:
        stack.enter_context(torch.inference_mode())
        if self._args.noise == protocol.NOISE_CONTRACT_CANONICAL:
          stack.enter_context(
              install_canonical_noise(
                  self._upstream,
                  self._video_init[request.noise_slice],
                  self._audio_init[request.noise_slice],
                  self._video_step[request.noise_slice],
                  self._audio_step[request.noise_slice],
                  torch,
              )
          )
        stack.enter_context(
            install_lifetime_wrappers(self._upstream, recorder)
        )
        if self._args.pipeline == 'one_stage':
          out = run_one_stage_clip(
              self._pipeline,
              self._upstream,
              prompt=prompt,
              seed=request.seed,
              profile=profile,
              torch_mod=torch,
          )
        else:
          out = self._pipeline(
              prompt=prompt,
              seed=request.seed,
              height=profile.height,
              width=profile.width,
              frame_rate=profile.fps,
              images=[],
              num_frames=profile.frames,
          )
        frames = torch.cat(list(out.video), dim=0)
      clip_timing = recorder.end()
    finally:
      self._active_recorder = None

    expected_shape = (profile.frames, profile.height, profile.width, 3)
    if tuple(frames.shape) != expected_shape:
      raise ValueError(
          f'upstream video_decoder returned shape {tuple(frames.shape)},'
          f' expected {expected_shape}'
      )
    sample_rate = getattr(out.audio, 'sampling_rate', None)
    if (
        not isinstance(sample_rate, (int, float))
        or isinstance(sample_rate, bool)
        or not math.isfinite(sample_rate)
        or int(sample_rate) <= 0
    ):
      raise ValueError(
          f'upstream audio_decoder returned invalid sampling_rate'
          f' {sample_rate!r}, expected positive integer'
      )

    # E6: postprocess and disk writes measured outside total_ms.
    t_post0 = self._clock()
    frames_u8 = frames_to_u8(frames, torch)
    waveform_f32, pcm16 = waveform_to_pcm16(out.audio.waveform)
    if int(waveform_f32.shape[1]) < 1:
      raise ValueError(
          f'upstream audio_decoder returned {int(waveform_f32.shape[1])}'
          ' audio samples, expected >= 1'
      )
    pixel_stats = compute_pixel_stats(frames, frames_u8)
    audio_stats = compute_audio_stats(waveform_f32, pcm16)
    t_post1 = self._clock()

    io_info = write_clip_outputs(
        self._out_dir,
        request.index,
        frames_u8,
        pcm16,
        int(out.audio.sampling_rate),
    )
    t_write1 = self._clock()

    degenerate = (
        not pixel_stats['finite']
        or pixel_stats['std'] < protocol.DEGENERATE_STD
        or not audio_stats['finite']
        or audio_stats['peak'] <= 0.0
    )
    quiet_audio = (
        audio_stats['finite']
        and audio_stats['peak'] > 0.0
        and audio_stats['rms_dbfs'] < protocol.SILENCE_DBFS
    )
    return ClipOutput(
        timing=clip_timing,
        postprocess_ms=(t_post1 - t_post0) * _MS_PER_S,
        write_ms=(t_write1 - t_post1) * _MS_PER_S,
        video_dir=io_info['video_dir'],
        video_frames=io_info['video_frames'],
        video_sha256=io_info['video_sha256'],
        audio=io_info['audio'],
        audio_sha256=io_info['audio_sha256'],
        audio_sample_rate=io_info['audio_sample_rate'],
        audio_channels=io_info['audio_channels'],
        audio_samples=io_info['audio_samples'],
        pixel_stats=pixel_stats,
        audio_stats=audio_stats,
        degenerate=degenerate,
        quiet_audio=quiet_audio,
    )

  def memory_stats(self) -> dict[str, Any]:
    """Returns the peak allocated and reserved CUDA memory in MiB.

    Both values are None when the backend does not run on a CUDA device.
    """
    if not self._cuda_device or self._torch is None or self._pipeline is None:
      return {
          'torch_max_memory_allocated_mib': self._peak_allocated_mib,
          'torch_max_memory_reserved_mib': self._peak_reserved_mib,
      }
    self._record_cuda_peaks()
    return {
        'torch_max_memory_allocated_mib': self._peak_allocated_mib,
        'torch_max_memory_reserved_mib': self._peak_reserved_mib,
    }

  def close(self) -> None:
    """Drops the pipeline and the noise tensors and empties the CUDA cache."""
    self._pipeline = None
    self._video_init = None
    self._audio_init = None
    self._video_step = None
    self._audio_step = None
    if self._cuda_device and self._torch is not None:
      self._torch.cuda.empty_cache()


@dataclasses.dataclass(frozen=True)
class RunPlan:
  """Validated preflight plan printed by `--dry_run` and used by `execute`.

  Attributes:
    config_id: Configuration id of the run.
    config: `config` section of the result.
    inputs: `inputs` section of the result.
    input_plan: Verified inputs and clip schedule of the run.
    upstream: Record of the upstream pin check.
    warnings: Warnings found during preflight.
    input_fingerprint: Fingerprint of `config` and `inputs`.
  """

  config_id: str
  config: dict[str, Any]
  inputs: dict[str, Any]
  input_plan: run_mod.InputPlan
  upstream: dict[str, Any]
  warnings: list[str]
  input_fingerprint: str

  def summary(self) -> dict[str, Any]:
    """Returns the plan as the JSON object that `--dry_run` prints."""
    return {
        'config_id': self.config_id,
        'config': self.config,
        'inputs': self.inputs,
        'schedule': [
            dataclasses.asdict(req) for req in self.input_plan.schedule
        ],
        'upstream': self.upstream,
        'warnings': list(self.warnings),
    }


def _deviations_for_args(args: argparse.Namespace) -> list[str]:
  devs = ['E1']
  if args.noise == protocol.NOISE_CONTRACT_CANONICAL:
    devs.append('E2')
  if args.pipeline == 'one_stage':
    devs.append('E3')
  devs.extend(['E4', 'E5', 'E6'])
  return devs


def build_plan(args: argparse.Namespace) -> RunPlan:
  """Validates inputs, model files and upstream pin (stdlib only)."""
  upstream_record, warnings = verify_upstream_pin(
      args.ltx_dir, allow_unpinned=args.allow_unpinned_upstream
  )
  for flag, path, allow_dir in (
      ('--transformer', args.transformer, False),
      ('--text_encoder', args.text_encoder, True),
      ('--video_vae', args.video_vae, False),
      ('--audio_vae', args.audio_vae, False),
  ):
    abs_path = os.path.abspath(path)
    if allow_dir:
      if not os.path.exists(abs_path):
        raise PreflightError(f'{flag} path not found: {abs_path}')
    elif not os.path.isfile(abs_path):
      raise PreflightError(f'{flag} file not found: {abs_path}')
  if args.spatial_upsampler is not None:
    abs_up = os.path.abspath(args.spatial_upsampler)
    if not os.path.isfile(abs_up):
      raise PreflightError(f'--spatial_upsampler file not found: {abs_up}')

  try:
    input_plan = run_mod.plan_inputs(
        args.inputs_dir, args.num_warmup, args.num_timed
    )
  except (ValueError, OSError) as e:
    raise PreflightError(str(e)) from e
  warnings.extend(input_plan.warnings)

  mode = protocol.torch_mode(args.quantization, args.offload)
  variant = args.variant or None
  profile = input_plan.profile
  cfg_id = protocol.config_id(
      result_mod.BACKEND_TORCH,
      mode,
      variant,
      protocol.MODEL,
      profile.name,
      args.env_name,
      result_mod.CACHE_NONE,
  )
  transformer_prec = (
      'bf16' if args.quantization == 'none' else args.quantization
  )
  config = {
      'backend': result_mod.BACKEND_TORCH,
      'mode': mode,
      'variant': variant,
      'model': protocol.MODEL,
      'pipeline': args.pipeline,
      'profile': profile.name,
      'frames': profile.frames,
      'height': profile.height,
      'width': profile.width,
      'fps': profile.fps,
      'steps': args.steps,
      'cfg_scale': 1.0,
      'batch': 1,
      'num_warmup': args.num_warmup,
      'num_timed': args.num_timed,
      'noise_contract': args.noise,
      'env_name': args.env_name,
      'cache_state': result_mod.CACHE_NONE,
      'precision': {
          'text_encoder': 'bf16',
          'transformer': transformer_prec,
          'upsampler': 'bf16' if args.pipeline == 'two_stage' else 'n/a',
          'video_vae': 'bf16',
          'audio_vae': 'bf16',
      },
      'accelerator': {
          'text_encoder': 'pytorch-eager',
          'transformer': (
              'pytorch-compile' if args.compile else 'pytorch-eager'
          ),
          'upsampler': (
              'pytorch-eager' if args.pipeline == 'two_stage' else 'n/a'
          ),
          'video_vae': 'pytorch-eager',
          'audio_vae': 'pytorch-eager',
      },
      'settings': {
          'pipeline': args.pipeline,
          'quantization': args.quantization,
          'offload': args.offload,
          'text_encoder_offload': args.text_encoder_offload,
          'noise': args.noise,
          'compile': bool(args.compile),
      },
      'deviations': _deviations_for_args(args),
  }
  model_record: dict[str, Any] = {
      'name': protocol.MODEL,
      'transformer': os.path.abspath(args.transformer),
      'text_encoder': os.path.abspath(args.text_encoder),
      'video_vae': os.path.abspath(args.video_vae),
      'audio_vae': os.path.abspath(args.audio_vae),
      'spatial_upsampler': (
          os.path.abspath(args.spatial_upsampler)
          if args.spatial_upsampler
          else None
      ),
  }
  inputs_record = input_plan.record(
      model=model_record,
      external_code=upstream_record,
      include_noise_files=(args.noise == protocol.NOISE_CONTRACT_CANONICAL),
  )
  fp = result_mod.input_fingerprint(config, inputs_record)
  return RunPlan(
      config_id=cfg_id,
      config=config,
      inputs=inputs_record,
      input_plan=input_plan,
      upstream=upstream_record,
      warnings=warnings,
      input_fingerprint=fp,
  )


def _merge_stage_peaks(
    clips: Sequence[Mapping[str, Any]],
) -> dict[str, float | None] | None:
  """Merges per-stage CUDA peak MiB across clips by taking the maximum."""
  merged: dict[str, float | None] = {}
  for clip in clips:
    peaks = clip.get('torch_stage_peaks_mib')
    if not isinstance(peaks, Mapping):
      continue
    for stage, val in peaks.items():
      if val is None:
        merged.setdefault(stage, None)
      else:
        prev = merged.get(stage)
        merged[stage] = float(val) if prev is None else max(prev, float(val))
  return merged or None


def execute(
    args: argparse.Namespace,
    plan: RunPlan,
    capture_console: bool,
    backend_factory: Callable[..., Any] | None = None,
) -> int:
  """Executes the planned PyTorch run, writing `result.json` even on failure.

  Args:
    args: Parsed command-line arguments of the driver.
    plan: Preflight plan of the run.
    capture_console: Whether to redirect stdout and stderr of the process
      into the run directory, unless `--no_capture_console` is set.
    backend_factory: Builds the backend from the arguments, the input plan
      and the run directory. None builds a `TorchLtx25Backend`.

  Returns:
    The exit status of the process.
  """
  out_dir = os.path.abspath(args.out_dir)
  try:
    state = result_mod.prepare_run_dir(
        out_dir, plan.config_id, plan.input_fingerprint, args.force
    )
  except (ValueError, OSError) as e:
    print(f'bench_ltx25_torch: {e}', file=sys.stderr)
    return result_mod.EXIT_PREFLIGHT

  if state == result_mod.RUN_ALREADY_COMPLETE:
    print(f'ALREADY_COMPLETE {out_dir}')
    run_mod.emit_result_line(
        None, out_dir, result_mod.STATUS_OK, result_mod.EXIT_OK
    )
    return result_mod.EXIT_OK

  real_stdout: int | None = None
  if capture_console and not args.no_capture_console:
    real_stdout = result_mod.capture_console(out_dir)
  result_mod.setup_logging(os.path.join(out_dir, result_mod.LOG_NAME))

  res = result_mod.empty_result()
  res['run'].update({
      'run_id': result_mod.new_run_id(),
      'config_id': plan.config_id,
      'input_fingerprint': plan.input_fingerprint,
      'script': os.path.basename(__file__),
      'argv': list(args.argv) if args.argv is not None else list(sys.argv[1:]),
      'started_utc': result_mod.utc_now(),
      'hostname': socket.gethostname(),
      'attempt': result_mod.attempt_number(out_dir),
  })
  res['config'] = json.loads(json.dumps(plan.config, allow_nan=False))
  res['inputs'] = json.loads(json.dumps(plan.inputs, allow_nan=False))
  res['software'] = result_mod.software_info(_TRACKED_PACKAGES)
  res['software']['upstream'] = json.loads(
      json.dumps(plan.upstream, allow_nan=False)
  )
  res['warnings'] = list(plan.warnings)
  res['gpu']['index'] = args.gpu_index

  sampler = vram_mod.NvidiaSmiSampler(
      gpu_index=args.gpu_index,
      interval_ms=args.vram_interval_ms,
      command=args.nvidia_smi_cmd,
  )
  sampler.track_pid(os.getpid())
  backend = None
  phase = result_mod.PHASE_PREFLIGHT
  exit_status = result_mod.EXIT_OK

  try:
    try:
      start_snap = run_mod.gpu_snapshot(args.gpu_index, args.nvidia_smi_cmd)
    # The GPU snapshot is optional metadata. Whatever nvidia-smi raises must
    # not stop the run.
    except Exception:  # pylint: disable=broad-exception-caught
      start_snap = None
    if start_snap is not None:
      res['gpu'].update({
          'name': start_snap.get('name'),
          'driver_version': start_snap.get('driver_version'),
          'memory_total_mib': start_snap.get('memory_total_mib'),
          'start': start_snap,
      })

    sampler.start()
    sampler.wait_for_idle_baseline()
    sampler.mark(vram_mod.MARK_IDLE_END)
    if start_snap is not None:
      gpu_warns, idle_util = run_mod.gpu_start_warnings(
          sampler, start_snap, [os.getpid()]
      )
      res['warnings'].extend(gpu_warns)
      if args.strict_gpu_idle and run_mod.WARNING_GPU_BUSY in gpu_warns:
        raise PreflightError(
            f'GPU busy at start (utilization {idle_util}% >'
            f' {run_mod.GPU_BUSY_UTILIZATION_PCT}%)'
        )

    phase = result_mod.PHASE_INIT
    factory = backend_factory or TorchLtx25Backend
    backend = factory(args, plan.input_plan, out_dir)
    init_info = backend.init()
    sampler.mark(vram_mod.MARK_INIT_END)

    if 'init' in init_info:
      res['init'].update(init_info['init'])
    if 'noise_contract' in init_info:
      res['config']['noise_contract'] = init_info['noise_contract']
    if 'precision' in init_info:
      res['config']['precision'].update(init_info['precision'])
    if 'accelerator' in init_info:
      res['config']['accelerator'].update(init_info['accelerator'])
    if 'settings' in init_info:
      res['config']['settings'].update(init_info['settings'])
    if 'packages' in init_info:
      res['software']['packages'].update(init_info['packages'])
    if 'warnings' in init_info:
      res['warnings'].extend(init_info['warnings'])

    phase = result_mod.PHASE_GENERATE
    for req in plan.input_plan.schedule:
      prompt_text = plan.input_plan.prompts[req.prompt_index]
      prompt_sha = hashlib.sha256(prompt_text.encode('utf-8')).hexdigest()
      clip_out = backend.generate(req)
      ct = clip_out.timing
      res['clips'].append({
          'index': req.index,
          'kind': req.kind,
          'seed': req.seed,
          'noise_slice': req.noise_slice,
          'prompt_index': req.prompt_index,
          'prompt_sha256': prompt_sha,
          'text_encode_ms': ct.text_encode_ms,
          'denoise_step_ms': list(ct.denoise_step_ms),
          'denoise_ms': ct.denoise_ms,
          'upscale_ms': ct.upscale_ms,
          'video_vae_decode_ms': ct.video_vae_decode_ms,
          'audio_vae_decode_ms': ct.audio_vae_decode_ms,
          'exec_ms': ct.exec_ms,
          'load_ms': ct.load_ms,
          'unload_ms': ct.unload_ms,
          'other_ms': ct.other_ms,
          'total_ms': ct.total_ms,
          'stages': dict(ct.stages),
          'postprocess_ms': clip_out.postprocess_ms,
          'write_ms': clip_out.write_ms,
          'video_dir': clip_out.video_dir,
          'video_frames': clip_out.video_frames,
          'video_sha256': clip_out.video_sha256,
          'audio': clip_out.audio,
          'audio_sha256': clip_out.audio_sha256,
          'audio_sample_rate': clip_out.audio_sample_rate,
          'audio_channels': clip_out.audio_channels,
          'audio_samples': clip_out.audio_samples,
          'pixel_stats': clip_out.pixel_stats,
          'audio_stats': clip_out.audio_stats,
          'degenerate': clip_out.degenerate,
          'quiet_audio': clip_out.quiet_audio,
          'torch_stage_peaks_mib': (
              dict(ct.torch_stage_peaks_mib)
              if ct.torch_stage_peaks_mib is not None
              else None
          ),
          'extra': {},
      })
      if (
          clip_out.quiet_audio
          and WARNING_QUIET_AUDIO not in res['warnings']
      ):
        res['warnings'].append(WARNING_QUIET_AUDIO)
      if clip_out.degenerate:
        raise DegenerateOutputError(
            f'clip {req.index} is degenerate'
            f' (pixel_stats={clip_out.pixel_stats},'
            f' audio_stats={clip_out.audio_stats})'
        )
    sampler.mark(vram_mod.MARK_GENERATE_END)
    res['status'] = result_mod.STATUS_OK
  # Every failure of the run, whatever its type, must be recorded in
  # `result.json` with its phase before the process exits.
  except Exception as e:  # pylint: disable=broad-exception-caught
    logging.exception('run failed in phase %s', phase)
    res['status'] = result_mod.STATUS_FAILED
    res['error'] = result_mod.error_record(phase, e)
    exit_status = run_mod.exit_status_for_phase(phase)
  finally:
    mem_stats = (
        run_mod.guarded_step(res, 'memory_stats', backend.memory_stats)
        if backend is not None
        else None
    )
    if backend is not None:
      run_mod.guarded_step(res, 'close_backend', backend.close)
    vram_out = run_mod.guarded_step(
        res, 'finish_vram', lambda: run_mod.finish_vram(sampler, out_dir)
    )
    if vram_out is not None:
      vram_section, vram_warns = vram_out
      if isinstance(mem_stats, Mapping):
        vram_section['torch_max_memory_allocated_mib'] = mem_stats.get(
            'torch_max_memory_allocated_mib'
        )
        vram_section['torch_max_memory_reserved_mib'] = mem_stats.get(
            'torch_max_memory_reserved_mib'
        )
      vram_section['torch_stage_peaks_mib'] = _merge_stage_peaks(res['clips'])
      res['vram'] = vram_section
      res['warnings'].extend(vram_warns)
    end_snap = run_mod.guarded_step(
        res,
        'gpu_end_snapshot',
        lambda: run_mod.gpu_snapshot(args.gpu_index, args.nvidia_smi_cmd),
    )
    if end_snap is not None:
      res['gpu']['end'] = end_snap
    res['run']['finished_utc'] = result_mod.utc_now()
    res['summary'] = result_mod.expected_summary(res)
    exit_status = run_mod.write_result(out_dir, res, exit_status)
    run_mod.emit_result_line(real_stdout, out_dir, res['status'], exit_status)

  return exit_status


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
  """Parses and validates CLI arguments.

  Args:
    argv: Command-line arguments without the program name. None parses
      `sys.argv[1:]`.

  Returns:
    The parsed arguments.
  """
  parser = argparse.ArgumentParser(
      description='PyTorch eager baseline driver for LTX-2.5.'
  )
  parser.add_argument(
      '--ltx_dir', required=True, help='Path to upstream Lightricks/LTX-2 repo.'
  )
  parser.add_argument(
      '--transformer',
      required=True,
      help='Transformer checkpoint (.safetensors).',
  )
  parser.add_argument(
      '--text_encoder', required=True, help='Gemma text encoder file or dir.'
  )
  parser.add_argument(
      '--video_vae', required=True, help='Video VAE checkpoint (.safetensors).'
  )
  parser.add_argument(
      '--audio_vae', required=True, help='Audio VAE + vocoder checkpoint.'
  )
  parser.add_argument(
      '--spatial_upsampler',
      default=None,
      help='Spatial upsampler checkpoint (required for --pipeline two_stage).',
  )
  parser.add_argument(
      '--inputs_dir', required=True, help='Canonical inputs directory.'
  )
  parser.add_argument(
      '--out_dir', required=True, help='Run output directory.'
  )
  parser.add_argument(
      '--pipeline',
      choices=protocol.PIPELINES,
      default=protocol.FORMAL_PIPELINE,
  )
  parser.add_argument(
      '--quantization',
      choices=protocol.QUANTIZATION_VALUES,
      default='fp8-cast',
  )
  parser.add_argument(
      '--offload', choices=protocol.OFFLOAD_VALUES, default='none'
  )
  parser.add_argument(
      '--text_encoder_offload', choices=protocol.OFFLOAD_VALUES, default='cpu'
  )
  parser.add_argument(
      '--noise',
      choices=(
          protocol.NOISE_CONTRACT_CANONICAL,
          protocol.NOISE_CONTRACT_UPSTREAM,
      ),
      default=protocol.NOISE_CONTRACT_CANONICAL,
  )
  parser.add_argument(
      '--compile',
      action='store_true',
      help=(
          'Enable upstream torch.compile on transformer blocks'
          ' (requires --variant).'
      ),
  )
  parser.add_argument(
      '--allow_unpinned_upstream',
      action='store_true',
      help='Warn instead of failing if upstream sha256 pin does not match.',
  )
  parser.add_argument('--num_warmup', type=int, default=2)
  parser.add_argument('--num_timed', type=int, default=5)
  parser.add_argument('--steps', type=int, default=None)
  parser.add_argument('--variant', default='')
  parser.add_argument('--env_name', default='unnamed')
  parser.add_argument('--gpu_index', type=int, default=0)
  parser.add_argument('--vram_interval_ms', type=int, default=100)
  parser.add_argument('--nvidia_smi_cmd', action='append', default=None)
  parser.add_argument('--strict_gpu_idle', action='store_true')
  parser.add_argument('--force', action='store_true')
  parser.add_argument('--dry_run', action='store_true')
  parser.add_argument('--no_capture_console', action='store_true')

  args = parser.parse_args(argv)
  expected_steps = protocol.FORMAL_STEPS[args.pipeline]
  if args.steps is None:
    args.steps = expected_steps
  elif args.steps != expected_steps:
    parser.error(
        f'--steps must be {expected_steps} for --pipeline {args.pipeline}, got'
        f' {args.steps}'
    )
  if args.pipeline == 'two_stage':
    if not args.spatial_upsampler:
      parser.error('--pipeline two_stage requires --spatial_upsampler')
    if args.noise != protocol.NOISE_CONTRACT_UPSTREAM:
      parser.error('--pipeline two_stage requires --noise upstream')
  if args.compile and not args.variant:
    parser.error('--compile requires --variant')
  if args.num_warmup < 0 or args.num_timed < 1:
    parser.error('--num_warmup must be >= 0 and --num_timed >= 1')
  if args.vram_interval_ms < 1:
    parser.error('--vram_interval_ms must be >= 1')
  try:
    protocol.config_id(
        result_mod.BACKEND_TORCH,
        protocol.torch_mode(args.quantization, args.offload),
        args.variant or None,
        protocol.MODEL,
        'f25_512x768',
        args.env_name,
        result_mod.CACHE_NONE,
    )
  except ValueError as e:
    parser.error(str(e))
  args.argv = None if argv is None else list(argv)
  return args


def main(
    argv: Sequence[str] | None = None,
    capture_console: bool = False,
    backend_factory: Callable[..., Any] | None = None,
) -> int:
  """Runs the PyTorch eager baseline, or prints its plan with `--dry_run`.

  Args:
    argv: Command-line arguments without the program name. None uses
      `sys.argv[1:]`.
    capture_console: Whether to redirect stdout and stderr of the process
      into the run directory.
    backend_factory: Builds the backend of the run. None builds a
      `TorchLtx25Backend`.

  Returns:
    The exit status of the process.
  """
  try:
    args = parse_args(argv)
  except SystemExit as e:
    return e.code if isinstance(e.code, int) else result_mod.EXIT_USAGE
  try:
    plan = build_plan(args)
  except PreflightError as e:
    print(f'bench_ltx25_torch: preflight failed: {e}', file=sys.stderr)
    return result_mod.EXIT_PREFLIGHT
  if args.dry_run:
    print(json.dumps(plan.summary(), indent=2, allow_nan=False))
    return result_mod.EXIT_OK
  return execute(args, plan, capture_console, backend_factory=backend_factory)


if __name__ == '__main__':
  sys.exit(main(capture_console=True))
