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
"""PyTorch side of the SeedVR2 benchmark: the upstream code, timed per stage.

Runs SeedVR2-3B one-step video restoration with the upstream
`ByteDance-Seed/SeedVR` code, loaded from a checkout at run time, on the
canonical inputs of a profile, and writes a run directory with `result.json`.

usage:
  bench_seedvr2_torch.py --seedvr_dir DIR --dit_checkpoint FILE
      --vae_checkpoint FILE --inputs_dir DIR --out_dir DIR
      [--mode {eager,compile}] [--offload {none,swap,upstream}]
      [--vae_posterior {mode,sample}] [--dit_weights {bf16,fp32}]
      [--color_fix {off,wavelet}] [--rope_table {bounded,upstream}]
      [--kernels {auto,upstream,shim}]
      [--write_png] [--allow_unpinned_upstream]
      [--num_warmup 2] [--num_timed 5] [--steps 1] [--variant LABEL]
      [--env_name NAME] [--gpu_index 0] [--vram_interval_ms 100]
      [--nvidia_smi_cmd ARG]... [--strict_gpu_idle] [--force] [--dry_run]
      [--no_capture_console]

One process restores `num_warmup + num_timed` clips. Clip `i` encodes the
canonical input tensor, uses slice `i` of the canonical noise files and is
timed in three stages (VAE encode, transformer, VAE decode) between borders at
which the GPU is synchronised. See README.md for how the run differs from the
upstream script.

There is no TensorRT mode: the attention of the transformer is a custom
variable-length CUDA operator that the torch TensorRT front ends do not
convert.

torch is imported when the backend starts, never for --help or --dry_run.

Exit status: 0 success, 1 internal error, 2 usage, 3 preflight failure,
4 backend init failure, 5 failure while generating.
"""

import argparse
from collections.abc import Callable, Iterator, Mapping, MutableMapping, Sequence
import contextlib
import dataclasses
import datetime
import importlib
import importlib.machinery
import importlib.metadata
import json
import logging
import os
import socket
import sys
import time
import types
from typing import Any

from litert.vendors.nvidia.benchmark.video.seedvr2 import protocol
from litert.vendors.nvidia.benchmark.video.seedvr2 import result as result_lib
from litert.vendors.nvidia.benchmark.video.seedvr2 import run as run_lib
from litert.vendors.nvidia.benchmark.video.seedvr2 import timing as timing_lib
from litert.vendors.nvidia.benchmark.video.seedvr2 import vram as vram_lib

# The upstream revision the benchmark was written against, and the files of
# it whose content decides what a run computes.
UPSTREAM_COMMIT = 'e4de8c24441a67e1b7df56abea10645059bb1185'
UPSTREAM_FILES_SHA256 = types.MappingProxyType({
    'projects/video_diffusion_sr/infer.py': (
        '8a4034c343cb8bdc816dc6e5686f8843be2812d7cc77786160a12af272d885ae'
    ),
    'projects/inference_seedvr2_3b.py': (
        '089de47cd576bfd51b63b77b8f430146ae85bdd98bc2076011f869e54e2922ee'
    ),
    'configs_3b/main.yaml': (
        '2606dcfde7544c3b69686b633411fcf6f37a4c159182596c4ce8347537d22f35'
    ),
    'models/video_vae_v3/s8_c16_t4_inflation_sd3.yaml': (
        '88135a1dd1d7fe0558c1d52633bb251cb3a86b420b98c416a735ab768e0f929d'
    ),
    'common/diffusion/samplers/euler.py': (
        '44505596662f3a1ce3794465089b84c644cccc9b155a51a1be85e77c1bc3ea86'
    ),
    'models/dit_v2/nadit.py': (
        'b0ad54bb9257ec0a1059b1b101bf395544c541cbb8ad04298ec17ff9d1639bc3'
    ),
    'models/video_vae_v3/modules/attn_video_vae.py': (
        '981faf238b040a9f62b29f4f10e3886ba7152ff24ece03713129f6f19ea44568'
    ),
    'pos_emb.pt': (
        'fa07a14844314772266b66c3b95deb0027696d8fe7065721263db5176f45d799'
    ),
    'neg_emb.pt': (
        '6a43e5800ef2354f1c156d27535834da055cbec8248298b8923492bba2076581'
    ),
})
UPSTREAM_CONFIG = ('configs_3b', 'main.yaml')
UPSTREAM_COLOR_FIX = 'projects/video_diffusion_sr/color_fix.py'
POS_EMBEDDING = 'pos_emb.pt'
NEG_EMBEDDING = 'neg_emb.pt'

MODE_EAGER = 'eager'
MODE_COMPILE = 'compile'
MODES = (MODE_EAGER, MODE_COMPILE)
OFFLOAD_NONE = 'none'
OFFLOAD_SWAP = 'swap'
OFFLOAD_UPSTREAM = 'upstream'
OFFLOADS = (OFFLOAD_NONE, OFFLOAD_SWAP, OFFLOAD_UPSTREAM)
POSTERIOR_MODE = 'mode'
POSTERIOR_SAMPLE = 'sample'
POSTERIORS = (POSTERIOR_MODE, POSTERIOR_SAMPLE)
DIT_WEIGHTS_BF16 = 'bf16'
DIT_WEIGHTS_FP32 = 'fp32'
DIT_WEIGHTS = (DIT_WEIGHTS_BF16, DIT_WEIGHTS_FP32)
COLOR_FIX_OFF = 'off'
COLOR_FIX_WAVELET = 'wavelet'
COLOR_FIXES = (COLOR_FIX_OFF, COLOR_FIX_WAVELET)
ROPE_TABLE_BOUNDED = 'bounded'
ROPE_TABLE_UPSTREAM = 'upstream'
ROPE_TABLES = (ROPE_TABLE_BOUNDED, ROPE_TABLE_UPSTREAM)
KERNELS_AUTO = 'auto'
KERNELS_UPSTREAM = 'upstream'
KERNELS_SHIM = 'shim'
KERNELS = (KERNELS_AUTO, KERNELS_UPSTREAM, KERNELS_SHIM)

ATTENTION_KERNEL_SHIM = 'torch-sdpa (shim)'
NORM_KERNEL_SHIM = 'torch (shim)'
FLASH_ATTN_MODULE = 'flash_attn'
APEX_MODULES = ('apex', 'apex.normalization')
ROPE_MODULE = 'models.dit_v2.rope'
ROPE_CLASS = 'NaMMRotaryEmbedding3d'
ROPE_MAX_VIDEO_DIMS = (1024, 128, 128)
ROPE_MAX_TEXT_DIM = 1024

CFG_SCALE = 1.0
CFG_RESCALE = 0.0
BATCH = 1
MASTER_ADDR = '127.0.0.1'
INIT_TIMEOUT_S = 3600

WARNING_UPSTREAM_UNPINNED = 'UPSTREAM_UNPINNED'

# Deviations from the upstream script; README.md describes each.
DEVIATION_INPUT = 'D1'
DEVIATION_NOISE = 'D2'
DEVIATION_RESIDENCY = 'D3'
DEVIATION_OUTPUT = 'D4'
DEVIATION_PROCESS = 'D5'
DEVIATION_DIT_BF16 = 'D6'
DEVIATION_KERNELS = 'D7'
DEVIATION_ROPE_TABLE = 'D8'

# Distributions whose versions the result records.
PACKAGES = (
    'torch',
    'torchvision',
    'numpy',
    'pillow',
    'einops',
    'omegaconf',
    'rotary-embedding-torch',
    'beartype',
    'tqdm',
    'diffusers',
    'safetensors',
    'flash-attn',
    'apex',
)
# Mapped files that show which CUDA and kernel builds a run really used.
LOADED_LIB_MARKERS = (
    'libcudart',
    'libcublas',
    'libcudnn',
    'flash_attn',
    'fused_layer_norm',
)

_MS_PER_S = 1000.0
_MIB = float(1 << 20)
_FRAME_GROUP = protocol.VAE_TEMPORAL


class PreflightError(Exception):
  """An input of the run is missing or wrong; nothing was started."""


class DegenerateOutputError(Exception):
  """A restored clip is flat or not finite."""


@dataclasses.dataclass(frozen=True)
class Plan:
  """Everything a run needs, resolved and checked before it starts.

  Attributes:
    config: The planned `config` section of the result.
    inputs: The planned `inputs` section of the result.
    config_id: Configuration id including the cache state.
    schedule: The clips to restore.
    input_plan: The verified inputs directory.
    seedvr_dir: Absolute path of the upstream checkout.
    dit_checkpoint: Absolute path of the transformer checkpoint.
    vae_checkpoint: Absolute path of the VAE checkpoint.
    upstream: What the run knows about the upstream checkout: its directory, the
      pinned commit, whether every pinned file matches, and the sha256 of each.
    warnings: Warnings found while planning.
  """

  config: dict[str, Any]
  inputs: dict[str, Any]
  config_id: str
  schedule: list[protocol.ClipRequest]
  input_plan: run_lib.InputPlan
  seedvr_dir: str
  dit_checkpoint: str
  vae_checkpoint: str
  upstream: dict[str, Any]
  warnings: list[str]

  def summary(self) -> dict[str, Any]:
    """The plan as the JSON object --dry_run prints."""
    return {
        'config_id': self.config_id,
        'config': self.config,
        'inputs': self.inputs,
        'schedule': [dataclasses.asdict(request) for request in self.schedule],
        'upstream': self.upstream,
        'warnings': self.warnings,
    }


@dataclasses.dataclass(frozen=True)
class ClipOutput:
  """What a backend returns for one clip.

  Attributes:
    timing: The stage durations.
    frames: The restored clip, a uint8 NumPy array `[T, H, W, 3]`, RGB.
    finite: Whether the decoded tensor had no NaN or Infinity.
    postprocess_ms: Time to turn the decoded tensor into `frames`.
    offload_ms: Time spent moving models between devices, or None when the
      models stay on the GPU.
    stage_peaks_mib: Peak torch allocation per stage, or None without CUDA.
  """

  timing: timing_lib.ClipTiming
  frames: Any
  finite: bool
  postprocess_ms: float
  offload_ms: float | None
  stage_peaks_mib: dict[str, float] | None


@dataclasses.dataclass(frozen=True)
class KernelInfo:
  """Which attention and normalisation kernels a run uses.

  Attributes:
    attention_kernel: `flash_attn <version>` or 'torch-sdpa (shim)'.
    norm_kernel: `apex <version>` or 'torch (shim)'.
    replaced: For every name this run put into `sys.modules`, the module that
      was there before, or None.
  """

  attention_kernel: str
  norm_kernel: str
  replaced: dict[str, types.ModuleType | None]

  @property
  def shimmed(self) -> bool:
    """Whether at least one kernel is a shim."""
    return bool(self.replaced)


class PeakMemory:
  """Tracks torch's peak GPU allocation over a run and per stage.

  torch keeps one peak counter per device. The tracker reads it at every stage
  border and resets it, so each reading is the peak of one stage; the maximum
  of all readings is the peak of the run.
  """

  def __init__(self, cuda: Any, device: Any):
    """Initializes the instance.

    Args:
      cuda: `torch.cuda`, or None when the models do not run on a GPU; the
        tracker then records nothing.
      device: The device whose counters are read.
    """
    self._cuda = cuda
    self._device = device
    self._max_allocated_mib: float | None = None
    self._max_reserved_mib: float | None = None
    self._stage_peaks_mib: dict[str, float] = {}

  def on_border(
      self, border: str, clip_peaks: MutableMapping[str, float]
  ) -> None:
    """Reads the peak since the previous border and resets the counters.

    Args:
      border: 'begin', or the stage the border closes.
      clip_peaks: Receives the peak allocation in MiB of a closed stage.
    """
    if self._cuda is None:
      return
    allocated = self._read()
    if border != timing_lib.BORDER_BEGIN:
      clip_peaks[border] = allocated
      self._stage_peaks_mib[border] = max(
          allocated, self._stage_peaks_mib.get(border, 0.0)
      )
    self._cuda.reset_peak_memory_stats(self._device)

  def stats(self) -> dict[str, Any]:
    """Returns the peaks of the run so far, in MiB.

    Returns:
      `torch_max_memory_allocated_mib` and `torch_max_memory_reserved_mib`
      over the whole run, and `torch_stage_peaks_mib`, the largest peak of
      each stage over all clips; each None when nothing was recorded.
    """
    if self._cuda is not None:
      self._read()
    stage_peaks_mib = None
    if self._stage_peaks_mib:
      stage_peaks_mib = {
          stage: self._stage_peaks_mib.get(stage)
          for stage in timing_lib.STAGES
      }
    return {
        'torch_max_memory_allocated_mib': self._max_allocated_mib,
        'torch_max_memory_reserved_mib': self._max_reserved_mib,
        'torch_stage_peaks_mib': stage_peaks_mib,
    }

  def _read(self) -> float:
    """Folds the counters into the run maxima; returns the allocation."""
    allocated = self._cuda.max_memory_allocated(self._device) / _MIB
    reserved = self._cuda.max_memory_reserved(self._device) / _MIB
    self._max_allocated_mib = max(allocated, self._max_allocated_mib or 0.0)
    self._max_reserved_mib = max(reserved, self._max_reserved_mib or 0.0)
    return allocated


def flash_attn_varlen_func(
    q: Any,
    k: Any,
    v: Any,
    cu_seqlens_q: Any,
    cu_seqlens_k: Any,
    max_seqlen_q: Any = None,
    max_seqlen_k: Any = None,
    **ignored: Any,
) -> Any:
  """Attention over packed variable-length sequences, with torch only.

  Stands in for `flash_attn.flash_attn_varlen_func` where that package cannot
  be installed. Segment `i` of the queries, `q[cu_seqlens_q[i] :
  cu_seqlens_q[i + 1]]`, attends to segment `i` of the keys and values.
  Segments are grouped by their `(query length, key length)`; each group runs
  as one batched `torch.nn.functional.scaled_dot_product_attention` call.

  Args:
    q: Queries, `[total_q, heads, dim]`.
    k: Keys, `[total_k, heads, dim]`.
    v: Values, `[total_k, heads, dim]`.
    cu_seqlens_q: Cumulative query lengths, `[segments + 1]`, starting at 0.
    cu_seqlens_k: Cumulative key lengths, `[segments + 1]`, starting at 0.
    max_seqlen_q: Unused; part of the flash_attn signature.
    max_seqlen_k: Unused; part of the flash_attn signature.
    **ignored: Other flash_attn arguments (`deterministic`, ...).

  Returns:
    `[total_q, heads, dim]` in the order and dtype of `q`.
  """
  del max_seqlen_q, max_seqlen_k, ignored
  torch = _import_torch()
  starts_q = [int(n) for n in cu_seqlens_q.tolist()]
  starts_k = [int(n) for n in cu_seqlens_k.tolist()]
  if len(starts_q) != len(starts_k):
    raise ValueError(
        f'{len(starts_q) - 1} query segments but {len(starts_k) - 1} key'
        ' segments'
    )
  groups: dict[tuple[int, int], list[int]] = {}
  for segment in range(len(starts_q) - 1):
    lengths = (
        starts_q[segment + 1] - starts_q[segment],
        starts_k[segment + 1] - starts_k[segment],
    )
    groups.setdefault(lengths, []).append(segment)
  out = torch.zeros(
      (q.shape[0], q.shape[1], v.shape[2]), dtype=q.dtype, device=q.device
  )
  for (length_q, length_k), segments in groups.items():
    if not length_q or not length_k:
      continue
    index_q = _segment_index(torch, starts_q, segments, length_q, q.device)
    index_k = _segment_index(torch, starts_k, segments, length_k, q.device)
    # [segments, length, heads, dim] -> [segments, heads, length, dim].
    attended = torch.nn.functional.scaled_dot_product_attention(
        q[index_q].transpose(1, 2),
        k[index_k].transpose(1, 2),
        v[index_k].transpose(1, 2),
    )
    out[index_q] = attended.transpose(1, 2).to(out.dtype)
  return out


def make_norm_shims() -> tuple[type[Any], type[Any]]:
  """Builds the torch stand-ins for apex's fused normalisation layers.

  Returns:
    `(FusedRMSNorm, FusedLayerNorm)`. `FusedLayerNorm` is
    `torch.nn.LayerNorm` (parameters `weight`, `bias`). `FusedRMSNorm` has
    the single parameter `weight` and computes
    `x * rsqrt(mean(x.float() ** 2, -1, keepdim=True) + eps)`, cast back to
    the dtype of `x`, times `weight` in that dtype.
  """
  torch = _import_torch()

  class FusedRMSNorm(torch.nn.Module):
    """Root-mean-square normalisation over the last dimension."""

    def __init__(
        self,
        normalized_shape: int | Sequence[int],
        eps: float = 1e-5,
        elementwise_affine: bool = True,
    ):
      super().__init__()
      if isinstance(normalized_shape, int):
        normalized_shape = (normalized_shape,)
      self.normalized_shape = tuple(normalized_shape)
      if len(self.normalized_shape) != 1:
        raise ValueError(
            'FusedRMSNorm normalises the last dimension only, got'
            f' normalized_shape {self.normalized_shape}'
        )
      self.eps = eps
      self.elementwise_affine = elementwise_affine
      if elementwise_affine:
        self.weight = torch.nn.Parameter(torch.ones(self.normalized_shape))
      else:
        self.register_parameter('weight', None)

    def forward(self, x: Any) -> Any:
      scale = torch.rsqrt(
          x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps
      )
      normalized = (x.float() * scale).to(x.dtype)
      if self.weight is None:
        return normalized
      # As apex under autocast: the weight takes the dtype of the input.
      return normalized * self.weight.to(x.dtype)

  class FusedLayerNorm(torch.nn.LayerNorm):
    """Layer normalisation: `torch.nn.LayerNorm` under apex's name."""

  return FusedRMSNorm, FusedLayerNorm


def install_kernels(mode: str) -> KernelInfo:
  """Makes `flash_attn` and `apex.normalization` importable for upstream.

  Args:
    mode: 'auto' uses each real package when it can be imported and a shim
      otherwise; 'upstream' requires both real packages; 'shim' always uses the
      shims.

  Returns:
    The kernels in use and the `sys.modules` entries this call replaced; pass
    it to `remove_kernels` when the run is over.

  Raises:
    ImportError: In mode 'upstream', if a real package cannot be imported.
  """
  replaced: dict[str, types.ModuleType | None] = {}
  flash_version = (
      None
      if mode == KERNELS_SHIM
      else _real_version(FLASH_ATTN_MODULE, 'flash-attn')
  )
  apex_version = (
      None if mode == KERNELS_SHIM else _real_version(APEX_MODULES[-1], 'apex')
  )
  if mode == KERNELS_UPSTREAM:
    missing = [
        name
        for name, version in (
            ('flash_attn', flash_version),
            ('apex', apex_version),
        )
        if version is None
    ]
    if missing:
      raise ImportError(
          f'--kernels upstream needs {missing}, which cannot be imported in'
          ' this environment'
      )
  if flash_version is None:
    shim = types.ModuleType(FLASH_ATTN_MODULE)
    shim.__spec__ = importlib.machinery.ModuleSpec(
        FLASH_ATTN_MODULE, loader=None, is_package=True
    )
    setattr(shim, '__path__', [])
    setattr(shim, 'flash_attn_varlen_func', flash_attn_varlen_func)
    setattr(shim, '__version__', 'shim')
    replaced[FLASH_ATTN_MODULE] = sys.modules.get(FLASH_ATTN_MODULE)
    sys.modules[FLASH_ATTN_MODULE] = shim
  if apex_version is None:
    rms_norm, layer_norm = make_norm_shims()
    package = types.ModuleType(APEX_MODULES[0])
    package.__spec__ = importlib.machinery.ModuleSpec(
        APEX_MODULES[0], loader=None, is_package=True
    )
    setattr(package, '__path__', [])
    setattr(package, '__version__', 'shim')
    normalization = types.ModuleType(APEX_MODULES[1])
    normalization.__spec__ = importlib.machinery.ModuleSpec(
        APEX_MODULES[1], loader=None, is_package=False
    )
    setattr(normalization, 'FusedRMSNorm', rms_norm)
    setattr(normalization, 'FusedLayerNorm', layer_norm)
    setattr(package, 'normalization', normalization)
    for name, module in zip(APEX_MODULES, (package, normalization)):
      replaced[name] = sys.modules.get(name)
      sys.modules[name] = module
  return KernelInfo(
      attention_kernel=(
          ATTENTION_KERNEL_SHIM
          if flash_version is None
          else f'flash_attn {flash_version}'
      ),
      norm_kernel=(
          NORM_KERNEL_SHIM if apex_version is None else f'apex {apex_version}'
      ),
      replaced=replaced,
  )


def remove_kernels(info: KernelInfo) -> None:
  """Undoes the `sys.modules` changes of `install_kernels`."""
  for name, previous in info.replaced.items():
    if previous is None:
      sys.modules.pop(name, None)
    else:
      sys.modules[name] = previous


def pad_frames(clip: Any) -> Any:
  """Pads a clip in time the way the upstream script does.

  A clip of one frame is unchanged; up to 4 frames are padded to 5; otherwise
  the clip is padded until `(frames - 1) % 4 == 0`. Padding repeats the last
  frame.

  Args:
    clip: A tensor `[batch, channels, frames, height, width]`.

  Returns:
    The clip, padded along dimension 2.
  """
  torch = _import_torch()
  frames = clip.shape[2]
  if frames == 1:
    return clip
  if frames <= _FRAME_GROUP:
    extra = _FRAME_GROUP - frames + 1
  else:
    extra = -(frames - 1) % _FRAME_GROUP
  if not extra:
    return clip
  return torch.cat([clip] + [clip[:, :, -1:]] * extra, dim=2)


def bounded_get_freqs(
    self: Any, vid_shape: Any, txt_shape: Any
) -> tuple[Any, Any]:
  """Bounded replacement for `NaMMRotaryEmbedding3d.get_freqs` (deviation D8).

  Identical to upstream's `get_freqs` except that the axial frequency tables
  are requested at the maxima of `vid_shape`/`txt_shape` instead of the
  hard-coded `(1024, 128, 128)` and `1024`. Exact for `freqs_for="lang"`
  because every entry depends only on its own index.

  Args:
    self: The `NaMMRotaryEmbedding3d` instance.
    vid_shape: Video grid shapes `[batch, 3]` as `(frames, height, width)`.
    txt_shape: Text sequence lengths `[batch, ...]`, read from column 0.

  Returns:
    `(vid_freqs, txt_freqs)`, the concatenated video and text rotary frequency
    tensors.
  """
  torch = _import_torch()
  pairs = list(zip(vid_shape.tolist(), txt_shape[:, 0].tolist()))
  if not pairs:
    raise ValueError('vid_shape and txt_shape must be non-empty')
  max_t = 0
  max_h = 0
  max_w = 0
  max_l = 0
  for (f, h, w), l in pairs:
    if f < 0 or h < 0 or w < 0 or l < 0:
      raise ValueError(
          f'negative RoPE shape ({f}, {h}, {w}) / {l} is not valid'
      )
    max_t = max(max_t, l + f)
    max_h = max(max_h, h)
    max_w = max(max_w, w)
    max_l = max(max_l, l)
  if (
      max_t > ROPE_MAX_VIDEO_DIMS[0]
      or max_h > ROPE_MAX_VIDEO_DIMS[1]
      or max_w > ROPE_MAX_VIDEO_DIMS[2]
      or max_l > ROPE_MAX_TEXT_DIM
  ):
    raise ValueError(
        f'RoPE table bounds ({max_t}, {max_h}, {max_w}) / {max_l} exceed'
        f' upstream limits {ROPE_MAX_VIDEO_DIMS} / {ROPE_MAX_TEXT_DIM}'
    )
  vid_freqs = self.get_axial_freqs(max_t, max_h, max_w)
  txt_freqs = self.get_axial_freqs(max_l)
  vid_freq_list, txt_freq_list = [], []
  for (f, h, w), l in pairs:
    vid_freq = vid_freqs[l : l + f, :h, :w].reshape(-1, vid_freqs.size(-1))
    txt_freq = txt_freqs[:l].repeat(1, 3).reshape(-1, vid_freqs.size(-1))
    vid_freq_list.append(vid_freq)
    txt_freq_list.append(txt_freq)
  return torch.cat(vid_freq_list, dim=0), torch.cat(txt_freq_list, dim=0)


def check_bounded_rope(rope_cls: Any, dit: Any = None) -> None:
  """Verifies that `rope_cls` computes index-wise `lang` axial frequencies.

  Args:
    rope_cls: Upstream's `NaMMRotaryEmbedding3d` class (or a test stand-in).
    dit: The loaded DiT module; when given, every `rope_cls` submodule in
      `dit.modules()` is checked (and at least one must exist).

  Raises:
    RuntimeError: If `freqs_for != 'lang'`, no `rope_cls` submodule exists in
      `dit`, or `get_axial_freqs` depends on the requested table size.
  """
  torch = _import_torch()
  if dit is not None:
    instances = [m for m in dit.modules() if isinstance(m, rope_cls)]
    if not instances:
      raise RuntimeError(
          f'bounded RoPE self-check failed: no {ROPE_CLASS} submodule found'
          ' in DiT'
      )
  else:
    instances = [rope_cls(dim=12)]
  for instance in instances:
    inner = getattr(instance, 'rope', instance)
    freqs_for = getattr(inner, 'freqs_for', None)
    if freqs_for != 'lang':
      raise RuntimeError(
          f'bounded RoPE requires freqs_for="lang", got {freqs_for!r}'
      )
  probe = instances[0]
  big_3d = probe.get_axial_freqs(6, 5, 4)
  small_3d = probe.get_axial_freqs(3, 2, 2)
  big_1d = probe.get_axial_freqs(6)
  small_1d = probe.get_axial_freqs(3)
  if hasattr(probe.get_axial_freqs, 'cache_clear'):
    probe.get_axial_freqs.cache_clear()
  if not torch.equal(big_3d[:3, :2, :2], small_3d) or not torch.equal(
      big_1d[:3], small_1d
  ):
    raise RuntimeError(
        'bounded RoPE self-check failed: get_axial_freqs depends on the'
        ' requested table size'
    )


def cast_dit_parameters_bf16(module: Any) -> None:
  """Casts floating-point parameters of `module` to bf16, keeping buffers.

  Calling `module.to(torch.bfloat16)` would also cast buffers such as the RoPE
  frequency table and change rotary angle precision; casting only floating-point
  parameters keeps buffers in fp32 while saving half the weight VRAM.

  Args:
    module: PyTorch module whose floating-point parameters are cast in place.
  """
  torch = _import_torch()
  for param in module.parameters():
    if param.is_floating_point():
      param.data = param.data.to(torch.bfloat16)


def restore_clip(
    runner: Any,
    clip: Any,
    dit_noise: Any,
    vae_eps: Any,
    pos: Any,
    neg: Any,
    *,
    device: Any,
    recorder: timing_lib.StageRecorder,
    offload: str,
    vae_posterior: str,
    move_log: list[float] | None = None,
) -> Any:
  """Restores one clip with the upstream runner and marks its stage borders.

  Args:
    runner: The upstream `VideoDiffusionInfer` with its models loaded.
    clip: The model input on the host, `[1, 3, T, H, W]` in `[-1, 1]`.
    dit_noise: Start noise of the transformer, `[16, t, H/8, W/8]`.
    vae_eps: Noise of the VAE posterior with the same shape; used only when
      `vae_posterior` is 'sample'.
    pos: The positive text embedding on the device.
    neg: The negative text embedding on the device.
    device: The device the models run on.
    recorder: Receives `begin` and one `mark` per stage.
    offload: 'none' keeps both models on the device; 'upstream' moves them
      between the device and the host exactly where the upstream script does.
    vae_posterior: 'mode' takes the mean of the VAE posterior; 'sample' takes
      `mean + std * vae_eps`.
    move_log: If given, receives the duration in seconds of every `.to()` call
      on the transformer and the VAE while the clip is restored.

  Returns:
    The decoded clip `[T, 3, H, W]` on the device, values around `[-1, 1]`.
  """
  torch = _import_torch()
  frames = clip.shape[2]
  upstream = offload == OFFLOAD_UPSTREAM
  swap = offload == OFFLOAD_SWAP
  if upstream:
    move_modules: tuple[Any, ...] = (runner.dit, runner.vae)
  elif swap:
    move_modules = (runner.dit,)
  else:
    move_modules = ()
  device_type = torch.device(device).type
  with _timed_moves(move_modules, move_log, recorder):
    recorder.begin()
    with torch.no_grad():
      if upstream:
        runner.dit.to('cpu')
        runner.vae.to(device)
      x = clip.to(device, getattr(torch, runner.config.vae.dtype))
      x = runner.vae.preprocess(pad_frames(x))
      posterior = runner.vae.encode(x).posterior
      if vae_posterior == POSTERIOR_SAMPLE:
        z = posterior.mean + posterior.std * vae_eps.to(posterior.mean)
      else:
        z = posterior.mode()
      if z.ndim == 4:
        z = z.unsqueeze(2)
      # b c t h w -> t h w c, then the scaling of the latent space.
      latent = z.permute(0, 2, 3, 4, 1)[0]
      latent = (
          latent - runner.config.vae.get('shifting_factor', 0.0)
      ) * runner.config.vae.scaling_factor
      if upstream:
        runner.vae.to('cpu')
        runner.dit.to(device)
    recorder.mark('vae_encode')
    if swap:
      runner.dit.to(device)
    # c t h w -> t h w c.
    noise = dit_noise.permute(1, 2, 3, 0).to(latent)
    condition = runner.get_condition(noise, task='sr', latent_blur=latent)
    before_decode_mark = (lambda: runner.dit.to('cpu')) if swap else None
    with _mark_at_decode(runner, recorder, before_mark=before_decode_mark):
      with torch.no_grad(), torch.autocast(
          device_type, torch.bfloat16, enabled=True
      ):
        samples = runner.inference(
            noises=[noise],
            conditions=[condition],
            dit_offload=upstream,
            texts_pos=[pos],
            texts_neg=[neg],
        )
      if upstream:
        runner.dit.to('cpu')
    recorder.mark('vae_decode')
  sample = samples[0]
  if sample.ndim == 3:
    sample = sample[:, None]
  # c t h w -> t c h w, without the frames the padding added.
  return sample.permute(1, 0, 2, 3)[:frames]


def to_uint8_frames(sample: Any) -> Any:
  """Converts a decoded clip to 8-bit frames with the upstream expression.

  Args:
    sample: The decoded clip `[T, 3, H, W]` on the host, in its own dtype.

  Returns:
    A uint8 NumPy array `[T, H, W, 3]`.
  """
  torch = _import_torch()
  sample = sample.permute(0, 2, 3, 1)
  sample = sample.clip(-1, 1).mul_(0.5).add_(0.5).mul_(255).round()
  return sample.to(torch.uint8).numpy()


class SeedVR2Backend:
  """Loads the upstream models once and restores clips with them.

  Everything that touches the upstream code or CUDA is in this class.
  """

  def __init__(self, args: argparse.Namespace, plan: Plan):
    """Initializes the backend without importing torch or upstream code.

    Args:
      args: Parsed command-line arguments controlling mode, offload, precision,
        and kernel selection.
      plan: Resolved run plan with verified paths, inputs, and clip schedule.
    """
    self._args = args
    self._plan = plan
    self._torch: Any = None
    self._runner: Any = None
    self._device: Any = None
    self._clip: Any = None
    self._pos: Any = None
    self._neg: Any = None
    self._color_fix: Callable[..., Any] | None = None
    self._kernels: KernelInfo | None = None
    self._rope_patch: tuple[Any, Any] | None = None
    self._previous_cwd: str | None = None
    self._previous_env: dict[str, str | None] = {}
    self._path_entry: str | None = None
    self._peaks = PeakMemory(None, None)

  def init(self) -> dict[str, Any]:
    """Imports torch and upstream, loads the models and the inputs.

    Returns:
      `init` with `import_ms`, `load_ms` and `compile_ms`; the `settings` and
      `deviations` that are only known now.
    """
    args = self._args
    plan = self._plan
    start = time.perf_counter()
    self._previous_cwd = os.getcwd()
    # Upstream reads its configuration relative to the working directory.
    os.chdir(plan.seedvr_dir)
    self._path_entry = plan.seedvr_dir
    sys.path.insert(0, plan.seedvr_dir)
    self._set_env('MASTER_ADDR', MASTER_ADDR)
    self._set_env('MASTER_PORT', str(_free_port()))
    self._kernels = install_kernels(args.kernels)
    torch = _import_torch()
    self._torch = torch
    config_lib = importlib.import_module('common.config')
    distributed = importlib.import_module('common.distributed')
    infer = importlib.import_module('projects.video_diffusion_sr.infer')
    omegaconf = importlib.import_module('omegaconf')
    if args.rope_table == ROPE_TABLE_BOUNDED:
      rope_mod = importlib.import_module(ROPE_MODULE)
      rope_cls = getattr(rope_mod, ROPE_CLASS)
      self._rope_patch = (rope_cls, rope_cls.get_freqs)
      rope_cls.get_freqs = bounded_get_freqs
    if args.color_fix == COLOR_FIX_WAVELET:
      self._color_fix = importlib.import_module(
          'projects.video_diffusion_sr.color_fix'
      ).wavelet_reconstruction
    imported = time.perf_counter()

    config = config_lib.load_config(os.path.join('.', *UPSTREAM_CONFIG))
    runner = infer.VideoDiffusionInfer(config)
    omegaconf.OmegaConf.set_readonly(runner.config, False)
    distributed.init_torch(
        cudnn_benchmark=False,
        timeout=datetime.timedelta(seconds=INIT_TIMEOUT_S),
    )
    self._device = distributed.get_device()
    runner.config.vae.checkpoint = plan.vae_checkpoint
    if args.dit_weights == DIT_WEIGHTS_BF16:
      runner.configure_dit_model(device='cpu', checkpoint=plan.dit_checkpoint)
      cast_dit_parameters_bf16(runner.dit)
      if args.offload == OFFLOAD_NONE:
        runner.dit.to(self._device)
    else:
      runner.configure_dit_model(device='cuda', checkpoint=plan.dit_checkpoint)
      if args.offload == OFFLOAD_SWAP:
        runner.dit.to('cpu')
    if self._rope_patch is not None:
      check_bounded_rope(self._rope_patch[0], runner.dit)
    runner.configure_vae_model()
    if hasattr(runner.vae, 'set_memory_limit'):
      runner.vae.set_memory_limit(**runner.config.vae.memory_limit)
    runner.config.diffusion.cfg.scale = CFG_SCALE
    runner.config.diffusion.cfg.rescale = CFG_RESCALE
    runner.config.diffusion.timesteps.sampling.steps = plan.config['steps']
    runner.configure_diffusion()
    if self._cuda():
      self._peaks = PeakMemory(torch.cuda, self._device)
    self._pos = torch.load(os.path.join(plan.seedvr_dir, POS_EMBEDDING)).to(
        self._device
    )
    self._neg = torch.load(os.path.join(plan.seedvr_dir, NEG_EMBEDDING)).to(
        self._device
    )
    if args.mode == MODE_COMPILE:
      # The compilation itself happens in the first warm-up clip.
      runner.dit = torch.compile(runner.dit)
    self._runner = runner
    self._clip = self._read_array(plan.input_plan.input_f32, None)
    if self._cuda():
      torch.cuda.empty_cache()
    self._sync()
    loaded = time.perf_counter()
    logging.info(
        'models loaded: attention %s, normalisation %s',
        self._kernels.attention_kernel,
        self._kernels.norm_kernel,
    )
    return {
        'init': {
            'import_ms': (imported - start) * _MS_PER_S,
            'load_ms': (loaded - imported) * _MS_PER_S,
            'compile_ms': 0.0,
        },
        'settings': {
            'attention_kernel': self._kernels.attention_kernel,
            'norm_kernel': self._kernels.norm_kernel,
        },
        'deviations': [DEVIATION_KERNELS] if self._kernels.shimmed else [],
    }

  def generate(self, request: protocol.ClipRequest) -> ClipOutput:
    """Restores one clip of the schedule."""
    args = self._args
    plan = self._plan
    torch = self._torch
    noise = self._read_array(plan.input_plan.dit_noise, request.noise_slice)
    eps = None
    if args.vae_posterior == POSTERIOR_SAMPLE:
      eps = self._read_array(plan.input_plan.vae_eps, request.noise_slice)
    peaks: dict[str, float] = {}
    moves: list[float] | None = (
        [] if args.offload != OFFLOAD_NONE else None
    )
    recorder = timing_lib.StageRecorder(
        sync=self._sync,
        on_border=lambda border: self._peaks.on_border(border, peaks),
    )
    sample = restore_clip(
        self._runner,
        self._clip,
        noise,
        eps,
        self._pos,
        self._neg,
        device=self._device,
        recorder=recorder,
        offload=args.offload,
        vae_posterior=args.vae_posterior,
        move_log=moves,
    )
    clip_timing = recorder.end()
    start = time.perf_counter()
    if self._color_fix is not None:
      reference = self._clip[0].permute(1, 0, 2, 3)[: sample.shape[0]]
      sample = self._color_fix(sample.to('cpu'), reference.to('cpu'))
    else:
      sample = sample.to('cpu')
    finite = bool(torch.isfinite(sample).all())
    frames = to_uint8_frames(sample)
    postprocess_ms = (time.perf_counter() - start) * _MS_PER_S
    return ClipOutput(
        timing=clip_timing,
        frames=frames,
        finite=finite,
        postprocess_ms=postprocess_ms,
        offload_ms=None if moves is None else sum(moves) * _MS_PER_S,
        stage_peaks_mib=peaks or None,
    )

  def memory_stats(self) -> dict[str, Any]:
    """Peak torch allocations of the run, in MiB."""
    return self._peaks.stats()

  def close(self) -> None:
    """Releases the models and undoes the changes to the process."""
    torch = self._torch
    self._runner = None
    self._clip = None
    self._pos = None
    self._neg = None
    if torch is not None:
      if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
      if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if self._rope_patch is not None:
      rope_cls, original = self._rope_patch
      rope_cls.get_freqs = original
      self._rope_patch = None
    if self._kernels is not None:
      remove_kernels(self._kernels)
      self._kernels = None
    if self._path_entry is not None and self._path_entry in sys.path:
      sys.path.remove(self._path_entry)
    self._path_entry = None
    for name, value in self._previous_env.items():
      if value is None:
        os.environ.pop(name, None)
      else:
        os.environ[name] = value
    self._previous_env = {}
    if self._previous_cwd is not None:
      os.chdir(self._previous_cwd)
      self._previous_cwd = None

  def _set_env(self, name: str, value: str) -> None:
    self._previous_env.setdefault(name, os.environ.get(name))
    os.environ[name] = value

  def _cuda(self) -> bool:
    return self._device is not None and self._device.type == 'cuda'

  def _sync(self) -> None:
    if self._cuda():
      self._torch.cuda.synchronize(self._device)

  def _read_array(self, path: str, k: int | None) -> Any:
    """Reads a float32 `.npy` file, or slice `k` of it, as a host tensor."""
    torch = self._torch
    header = protocol.read_npy_header(path)
    if k is None:
      shape = header.shape
      with open(path, 'rb') as f:
        f.seek(header.data_offset)
        payload = f.read()
    else:
      shape = header.shape[1:]
      payload = protocol.read_npy_slice(path, header, k)
    return torch.frombuffer(bytearray(payload), dtype=torch.float32).reshape(
        shape
    )


def make_backend(args: argparse.Namespace, plan: Plan) -> SeedVR2Backend:
  """Builds the backend that runs the upstream code."""
  return SeedVR2Backend(args, plan)


def check_upstream(
    seedvr_dir: str, allow_unpinned: bool
) -> tuple[dict[str, Any], list[str]]:
  """Compares the pinned files of an upstream checkout with their sha256.

  Args:
    seedvr_dir: The checkout.
    allow_unpinned: Accept a checkout whose files are missing or different.

  Returns:
    `(record, warnings)`: the `software.upstream` record of the result, and
    `UPSTREAM_UNPINNED` if a file is missing or different.

  Raises:
    PreflightError: Naming the first file that is missing or different,
      unless `allow_unpinned`.
  """
  files: dict[str, str | None] = {}
  problems = []
  for relative, expected in UPSTREAM_FILES_SHA256.items():
    path = os.path.join(seedvr_dir, *relative.split('/'))
    if not os.path.isfile(path):
      files[relative] = None
      problems.append(f'{path}: missing from the upstream checkout')
      continue
    files[relative] = protocol.sha256_file(path)
    if files[relative] != expected:
      problems.append(
          f'{path}: sha256 {files[relative]} differs from the pinned'
          f' {expected} of upstream commit {UPSTREAM_COMMIT}'
      )
  if problems and not allow_unpinned:
    raise PreflightError(
        f'{problems[0]} ({len(problems)} of {len(files)} pinned files are'
        ' missing or different; --allow_unpinned_upstream runs anyway)'
    )
  record = {
      'dir': seedvr_dir,
      'commit': UPSTREAM_COMMIT,
      'pinned': not problems,
      'files': files,
  }
  return record, [WARNING_UPSTREAM_UNPINNED] if problems else []


def build_plan(args: argparse.Namespace) -> Plan:
  """Resolves and checks everything the run needs.

  Args:
    args: The parsed command line.

  Returns:
    The resolved `Plan` for the run.

  Raises:
    PreflightError: If an input is missing or wrong; the message names it.
  """
  try:
    input_plan = run_lib.plan_inputs(
        args.inputs_dir, args.num_warmup, args.num_timed
    )
  except ValueError as e:
    raise PreflightError(str(e)) from e
  seedvr_dir = os.path.abspath(args.seedvr_dir)
  paths = {}
  for flag in ('dit_checkpoint', 'vae_checkpoint'):
    paths[flag] = os.path.abspath(vars(args)[flag])
    if not os.path.isfile(paths[flag]):
      raise PreflightError(f'--{flag} {paths[flag]}: not a file')
  upstream, warnings = check_upstream(seedvr_dir, args.allow_unpinned_upstream)
  if args.color_fix == COLOR_FIX_WAVELET and not os.path.isfile(
      os.path.join(seedvr_dir, *UPSTREAM_COLOR_FIX.split('/'))
  ):
    raise PreflightError(
        f'--color_fix wavelet needs {UPSTREAM_COLOR_FIX} in {seedvr_dir};'
        ' the upstream repository does not contain that file'
    )
  profile = input_plan.profile
  config = _plan_config(args, profile)
  config_id = protocol.config_id(
      result_lib.BACKEND_TORCH,
      args.mode,
      args.variant,
      protocol.MODEL,
      profile.name,
      args.env_name,
      result_lib.CACHE_NONE,
  )
  return Plan(
      config=config,
      inputs=input_plan.record(),
      config_id=config_id,
      schedule=input_plan.schedule,
      input_plan=input_plan,
      seedvr_dir=seedvr_dir,
      dit_checkpoint=paths['dit_checkpoint'],
      vae_checkpoint=paths['vae_checkpoint'],
      upstream=upstream,
      warnings=warnings,
  )


def read_loaded_libs(maps_text: str) -> list[str]:
  """Returns the GPU libraries mapped into a process.

  Args:
    maps_text: Content of `/proc/<pid>/maps`.

  Returns:
    The distinct mapped files whose name contains one of
    `LOADED_LIB_MARKERS`, sorted. They show which CUDA libraries and which
    attention and normalisation kernels a run really used.
  """
  paths = set()
  for line in maps_text.splitlines():
    fields = line.split(None, 5)
    if len(fields) < 6 or not fields[5].startswith('/'):
      continue
    path = fields[5]
    name = os.path.basename(path)
    if any(marker in name for marker in LOADED_LIB_MARKERS):
      paths.add(path)
  return sorted(paths)


def pixel_stats(frames: Any, finite: bool) -> dict[str, Any]:
  """Statistics of an 8-bit clip.

  Args:
    frames: `[T, H, W, 3]` uint8 NumPy array.
    finite: Whether the tensor it came from had no NaN or Infinity.

  Returns:
    `mean`, `std`, `min`, `max` over all values, and `finite`.
  """
  return {
      'mean': float(frames.mean()),
      'std': float(frames.std()),
      'min': int(frames.min()),
      'max': int(frames.max()),
      'finite': finite,
  }


def save_frame_pngs(frames: Any, directory: str) -> None:
  """Writes the frames of a clip as `frame_<tttt>.png` into a directory."""
  # Loaded by name: --help and --dry_run do not require pillow.
  pil_image = importlib.import_module('PIL.Image')

  os.makedirs(directory)
  for index, frame in enumerate(frames):
    pil_image.fromarray(frame).save(
        os.path.join(directory, f'frame_{index:04d}.png'), format='PNG'
    )


def execute(
    args: argparse.Namespace,
    plan: Plan,
    backend_factory: Callable[[argparse.Namespace, Plan], Any],
    capture_console: bool = False,
) -> int:
  """Runs a planned benchmark and writes its result directory.

  Args:
    args: The parsed command line.
    plan: Its plan.
    backend_factory: Builds the object that loads the models and restores clips;
      tests pass a fake.
    capture_console: Redirect stdout and stderr of the process into
      `console.log` of the run directory for the rest of the process.

  Returns:
    The exit status.
  """
  out_dir = os.path.abspath(args.out_dir)
  fingerprint = result_lib.input_fingerprint(plan.config, plan.inputs)
  try:
    state = result_lib.prepare_run_dir(
        out_dir, plan.config_id, fingerprint, args.force
    )
  except (ValueError, OSError) as e:
    print(f'bench_seedvr2_torch: preflight failed: {e}', file=sys.stderr)
    return result_lib.EXIT_PREFLIGHT
  if state == result_lib.RUN_ALREADY_COMPLETE:
    print(f'ALREADY_COMPLETE {out_dir}')
    return result_lib.EXIT_OK
  real_stdout = (
      result_lib.capture_console(out_dir)
      if capture_console and not args.no_capture_console
      else None
  )
  result_lib.setup_logging(os.path.join(out_dir, result_lib.LOG_NAME))
  run = _Run(args, plan, out_dir, fingerprint)
  exit_status = run.execute(backend_factory)
  run_lib.emit_result_line(real_stdout, out_dir, run.status, exit_status)
  return exit_status


class _Run:
  """One attempt at a planned run: its result and its VRAM sampler."""

  def __init__(
      self, args: argparse.Namespace, plan: Plan, out_dir: str, fingerprint: str
  ):
    self._args = args
    self._plan = plan
    self._out_dir = out_dir
    self._smi_command = args.nvidia_smi_cmd or None
    self._sampler = vram_lib.NvidiaSmiSampler(
        gpu_index=args.gpu_index,
        interval_ms=args.vram_interval_ms,
        command=self._smi_command,
    )
    self._backend: Any = None
    self._phase = result_lib.PHASE_PREFLIGHT
    result = result_lib.empty_result()
    result['run'] = {
        'run_id': result_lib.new_run_id(),
        'config_id': plan.config_id,
        'input_fingerprint': fingerprint,
        'script': os.path.basename(__file__),
        'argv': list(sys.argv[1:] if args.argv is None else args.argv),
        'started_utc': result_lib.utc_now(),
        'finished_utc': None,
        'hostname': socket.gethostname(),
        'attempt': result_lib.attempt_number(out_dir),
    }
    result['config'] = json.loads(json.dumps(plan.config, allow_nan=False))
    result['inputs'] = plan.inputs
    result['software'] = result_lib.software_info(PACKAGES)
    result['software']['upstream'] = plan.upstream
    result['gpu']['index'] = args.gpu_index
    result['warnings'] = list(plan.warnings)
    self._result = result

  @property
  def status(self) -> str:
    """Status of the result: 'ok' or 'failed'."""
    return self._result['status']

  def execute(self, backend_factory: Callable[..., Any]) -> int:
    """Runs all phases; always writes `result.json`. Returns the status."""
    result = self._result
    exit_status = result_lib.EXIT_OK
    try:
      self._preflight()
      self._phase = result_lib.PHASE_INIT
      self._init(backend_factory)
      self._phase = result_lib.PHASE_GENERATE
      self._generate()
      self._phase = result_lib.PHASE_FINALIZE
      result['status'] = result_lib.STATUS_OK
    # Whatever failed, the result file must record it.
    # pylint: disable-next=broad-exception-caught
    except (Exception, KeyboardInterrupt) as e:
      logging.exception('run failed in phase %s', self._phase)
      result['status'] = result_lib.STATUS_FAILED
      result['error'] = result_lib.error_record(self._phase, e)
      exit_status = run_lib.exit_status_for_phase(self._phase)
    try:
      self._finalize()
    # Record any finalize failure so write_result still writes result.json.
    except Exception as e:  # pylint: disable=broad-exception-caught
      logging.exception('could not finalize the result')
      result['status'] = result_lib.STATUS_FAILED
      if result['error'] is None:
        result['error'] = result_lib.error_record(result_lib.PHASE_FINALIZE, e)
      exit_status = exit_status or result_lib.EXIT_INTERNAL
    return run_lib.write_result(self._out_dir, result, exit_status)

  def _preflight(self) -> None:
    """Output directory, VRAM baseline and the GPU's state."""
    args = self._args
    result = self._result
    os.makedirs(os.path.join(self._out_dir, result_lib.OUTPUTS_DIR))
    self._sampler.start()
    self._sampler.track_pid(os.getpid())
    if not self._sampler.wait_for_idle_baseline():
      logging.warning(
          'the GPU did not settle at or below %d %% utilization within %g s,'
          ' or nvidia-smi gives no samples; the idle baseline is what the'
          ' last samples show',
          vram_lib.IDLE_UTILIZATION_PCT,
          vram_lib.IDLE_SETTLE_TIMEOUT_S,
      )
    self._sampler.mark(vram_lib.MARK_IDLE_END)
    gpu = self._gpu_snapshot()
    result['gpu'].update({
        'name': gpu['name'],
        'driver_version': gpu['driver_version'],
        'memory_total_mib': gpu['memory_total_mib'],
        'start': gpu,
    })
    warnings, idle_utilization = run_lib.gpu_start_warnings(
        self._sampler, gpu, [os.getpid()]
    )
    result['warnings'] += warnings
    if run_lib.WARNING_GPU_BUSY in warnings and args.strict_gpu_idle:
      raise PreflightError(
          'the GPU is busy before the run (utilization up to'
          f' {idle_utilization} %) and --strict_gpu_idle is set'
      )

  def _init(self, backend_factory: Callable[..., Any]) -> None:
    """Loads the backend and records what is only known afterwards."""
    result = self._result
    start = time.perf_counter()
    self._backend = backend_factory(self._args, self._plan)
    info = self._backend.init()
    total_ms = (time.perf_counter() - start) * _MS_PER_S
    self._sampler.mark(vram_lib.MARK_INIT_END)
    init = {**dict.fromkeys(result_lib.INIT_KEYS), **info['init']}
    init['total_ms'] = total_ms
    known_ms = sum(
        init[key] or 0.0 for key in ('import_ms', 'load_ms', 'compile_ms')
    )
    init['other_ms'] = max(total_ms - known_ms, 0.0)
    result['init'] = init
    result['config']['settings'].update(info.get('settings', {}))
    result['config']['precision'].update(info.get('precision', {}))
    for deviation in info.get('deviations', []):
      if deviation not in result['config']['deviations']:
        result['config']['deviations'].append(deviation)
    result['config']['deviations'].sort(
        key=lambda d: (
            int(d[1:]) if d.startswith('D') and d[1:].isdigit() else 99
        )
    )
    result['software']['loaded_libs'] = _loaded_libs()
    # Versions as they are after the imports of the backend.
    result['software']['packages'] = result_lib.collect_packages(PACKAGES)

  def _generate(self) -> None:
    """Restores and records every clip of the schedule."""
    args = self._args
    plan = self._plan
    result = self._result
    profile = plan.input_plan.profile
    shape = (profile.frames, profile.height, profile.width, 3)
    for request in plan.schedule:
      output = self._backend.generate(request)
      frames = output.frames
      if tuple(frames.shape) != shape or str(frames.dtype) != 'uint8':
        raise RuntimeError(
            f'clip {request.index}: the backend returned'
            f' {frames.dtype} {list(frames.shape)}, expected uint8'
            f' {list(shape)}'
        )
      name = f'clip_{request.index:03d}'
      relative = os.path.join(result_lib.OUTPUTS_DIR, f'{name}.npy')
      path = os.path.join(self._out_dir, relative)
      start = time.perf_counter()
      protocol.write_npy(path, protocol.DESCR_U8, shape, frames.tobytes())
      if args.write_png:
        save_frame_pngs(
            frames, os.path.join(self._out_dir, result_lib.OUTPUTS_DIR, name)
        )
      write_ms = (time.perf_counter() - start) * _MS_PER_S
      stats = pixel_stats(frames, output.finite)
      degenerate = not stats['finite'] or stats['std'] < protocol.DEGENERATE_STD
      clip_timing = output.timing
      result['clips'].append({
          'index': request.index,
          'kind': request.kind,
          'seed': request.seed,
          'noise_slice': request.noise_slice,
          'vae_encode_ms': clip_timing.vae_encode_ms,
          'dit_ms': clip_timing.dit_ms,
          'vae_decode_ms': clip_timing.vae_decode_ms,
          'total_ms': clip_timing.total_ms,
          'wall_ms': clip_timing.wall_ms,
          'offload_ms': output.offload_ms,
          'postprocess_ms': output.postprocess_ms,
          'write_ms': write_ms,
          'output': relative,
          'output_sha256': protocol.sha256_file(path),
          'pixel_stats': stats,
          'degenerate': degenerate,
          'torch_stage_peaks_mib': output.stage_peaks_mib,
          'extra': {},
      })
      logging.info(
          'clip %d (%s): total %.1f ms, vae encode %.1f ms, dit %.1f ms, vae'
          ' decode %.1f ms',
          request.index,
          request.kind,
          clip_timing.total_ms,
          clip_timing.vae_encode_ms,
          clip_timing.dit_ms,
          clip_timing.vae_decode_ms,
      )
      if degenerate:
        raise DegenerateOutputError(
            f'clip {request.index} is degenerate: finite={stats["finite"]},'
            f' std={stats["std"]:.3f}'
        )
    self._sampler.mark(vram_lib.MARK_GENERATE_END)

  def _finalize(self) -> None:
    """Releases the backend, stops sampling and completes the result.

    Each step that touches the backend or the GPU is guarded on its own: a
    failure there (for example a CUDA error while reading allocator
    statistics, after CUDA already failed the run) is logged and recorded as
    a warning. Whatever happens, the sampler is stopped and the summary and
    the finish time are set, so the result that is written validates.
    """
    result = self._result
    try:
      memory_stats = None
      if self._backend is not None:
        memory_stats = self._guarded('memory_stats', self._backend.memory_stats)
      # The GPU as the last clip left it, before the models are released.
      gpu_end = self._guarded('gpu_snapshot', self._gpu_snapshot)
      if gpu_end is not None:
        result['gpu']['end'] = gpu_end
      if self._backend is not None:
        self._guarded('close', self._backend.close)
      self._finalize_vram(memory_stats or {})
    finally:
      self._sampler.stop()
      result['summary'] = result_lib.expected_summary(result)
      result['run']['finished_utc'] = result_lib.utc_now()

  def _guarded(self, name: str, step: Callable[[], Any]) -> Any:
    """Runs a teardown step; returns its value, or None if it raised."""
    return run_lib.guarded_step(self._result, name, step)

  def _finalize_vram(self, memory_stats: Mapping[str, Any]) -> None:
    """Stops the sampler and fills the `vram` section and its CSV files."""
    result = self._result
    vram, warnings = run_lib.finish_vram(self._sampler, self._out_dir)
    for key in (
        'torch_max_memory_allocated_mib',
        'torch_max_memory_reserved_mib',
        'torch_stage_peaks_mib',
    ):
      vram[key] = memory_stats.get(key)
    result['vram'] = vram
    result['warnings'] += warnings

  def _gpu_snapshot(self) -> dict[str, Any]:
    return run_lib.gpu_snapshot(self._args.gpu_index, self._smi_command)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
  """Parses the command line; usage errors exit with status 2."""
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument(
      '--seedvr_dir',
      required=True,
      help='Checkout of the upstream ByteDance-Seed/SeedVR repository.',
  )
  parser.add_argument(
      '--dit_checkpoint',
      required=True,
      help='Checkpoint of the SeedVR2-3B transformer (state dict).',
  )
  parser.add_argument(
      '--vae_checkpoint', required=True, help='Checkpoint of the video VAE.'
  )
  parser.add_argument(
      '--inputs_dir',
      required=True,
      help='Inputs directory of a profile, from make_video_inputs.py.',
  )
  parser.add_argument('--out_dir', required=True, help='Run directory.')
  parser.add_argument(
      '--mode',
      default=MODE_EAGER,
      choices=MODES,
      help='eager, or compile: torch.compile of the transformer.',
  )
  parser.add_argument(
      '--offload',
      default=OFFLOAD_NONE,
      choices=OFFLOADS,
      help=(
          'none keeps both models on the GPU (formal default); swap keeps the'
          ' VAE on the GPU and moves only the DiT around sampling (needs'
          ' --variant); upstream moves both models as the upstream script does'
          ' (needs --variant).'
      ),
  )
  parser.add_argument(
      '--vae_posterior',
      default=POSTERIOR_MODE,
      choices=POSTERIORS,
      help=(
          'mode takes the mean of the VAE posterior; sample adds the canonical'
          ' VAE noise times its standard deviation (needs --variant).'
      ),
  )
  parser.add_argument(
      '--dit_weights',
      default=DIT_WEIGHTS_BF16,
      choices=DIT_WEIGHTS,
      help=(
          'bf16 casts transformer parameters (keeping fp32 buffers) on CPU'
          ' before moving to the GPU (formal default, deviation D6); fp32'
          ' keeps upstream fp32 weights (needs --variant).'
      ),
  )
  parser.add_argument(
      '--color_fix',
      default=COLOR_FIX_OFF,
      choices=COLOR_FIXES,
      help=(
          "wavelet applies upstream's optional colour fix, if the checkout has"
          ' it (needs --variant).'
      ),
  )
  parser.add_argument(
      '--rope_table',
      default=ROPE_TABLE_BOUNDED,
      choices=ROPE_TABLES,
      help=(
          "bounded sizes the 3D RoPE table to the clip's maxima (deviation"
          " D8); upstream allocates upstream's fixed 1024x128x128 table"
          ' (needs --variant).'
      ),
  )
  parser.add_argument(
      '--kernels',
      default=KERNELS_AUTO,
      choices=KERNELS,
      help=(
          'auto uses flash_attn and apex when they can be imported and torch'
          ' stand-ins otherwise; upstream requires both; shim always uses the'
          ' stand-ins.'
      ),
  )
  parser.add_argument(
      '--write_png',
      action='store_true',
      help='Also write every frame as outputs/clip_<iii>/frame_<tttt>.png.',
  )
  parser.add_argument(
      '--allow_unpinned_upstream',
      action='store_true',
      help='Run with an upstream checkout whose pinned files differ.',
  )
  parser.add_argument('--num_warmup', type=int, default=2)
  parser.add_argument(
      '--num_timed', type=int, default=timing_lib.FORMAL_MIN_TIMED
  )
  parser.add_argument(
      '--steps',
      type=int,
      default=protocol.FORMAL_STEPS,
      help='Denoising steps per clip (default: %(default)s, the formal count).',
  )
  parser.add_argument('--env_name', default='unnamed')
  parser.add_argument('--variant', default='')
  parser.add_argument('--gpu_index', type=int, default=0)
  parser.add_argument('--vram_interval_ms', type=int, default=100)
  parser.add_argument(
      '--nvidia_smi_cmd',
      action='append',
      help='argv of the nvidia-smi command, one flag per element (tests).',
  )
  parser.add_argument('--strict_gpu_idle', action='store_true')
  parser.add_argument('--force', action='store_true')
  parser.add_argument('--dry_run', action='store_true')
  parser.add_argument(
      '--no_capture_console',
      action='store_true',
      help=(
          'Leave stdout and stderr on the console instead of redirecting'
          ' them into <out_dir>/console.log.'
      ),
  )
  args = parser.parse_args(argv)
  args.argv = None if argv is None else list(argv)
  problem = _usage_problem(args)
  if problem:
    parser.error(problem)
  return args


def main(
    argv: Sequence[str] | None = None,
    capture_console: bool = False,
    backend_factory: Callable[[argparse.Namespace, Plan], Any] | None = None,
) -> int:
  """Runs the benchmark for a command line.

  Args:
    argv: The arguments; None means `sys.argv[1:]`.
    capture_console: Redirect stdout and stderr into the run directory once it
      exists. The program entry point passes True; in-process callers leave
      their own console alone.
    backend_factory: Builds the backend; tests pass a fake. By default the
      backend that runs the upstream code.

  Returns:
    The exit status.
  """
  try:
    args = parse_args(argv)
  except SystemExit as e:
    return e.code if isinstance(e.code, int) else result_lib.EXIT_USAGE
  try:
    plan = build_plan(args)
  except PreflightError as e:
    print(f'bench_seedvr2_torch: preflight failed: {e}', file=sys.stderr)
    return result_lib.EXIT_PREFLIGHT
  if args.dry_run:
    print(json.dumps(plan.summary(), indent=2, allow_nan=False))
    return result_lib.EXIT_OK
  return execute(args, plan, backend_factory or make_backend, capture_console)


def _usage_problem(args: argparse.Namespace) -> str | None:
  """Returns what is wrong with the combination of arguments, or None."""
  if args.steps < 1 or args.num_warmup < 0 or args.num_timed < 1:
    return '--steps and --num_timed must be >= 1, --num_warmup >= 0'
  if args.vram_interval_ms < 1:
    return '--vram_interval_ms must be >= 1'
  non_default = []
  if args.offload != OFFLOAD_NONE:
    non_default.append(f'--offload {args.offload}')
  if args.dit_weights == DIT_WEIGHTS_FP32:
    non_default.append('--dit_weights fp32')
  if args.color_fix == COLOR_FIX_WAVELET:
    non_default.append('--color_fix wavelet')
  if args.vae_posterior == POSTERIOR_SAMPLE:
    non_default.append('--vae_posterior sample')
  if args.rope_table == ROPE_TABLE_UPSTREAM:
    non_default.append('--rope_table upstream')
  if non_default and not args.variant:
    return (
        f'{", ".join(non_default)} requires a --variant label so that the run'
        ' never shares a config id with the default configuration'
    )
  try:
    protocol.config_id(
        result_lib.BACKEND_TORCH,
        args.mode,
        args.variant,
        protocol.MODEL,
        'profile',
        args.env_name,
        result_lib.CACHE_NONE,
    )
  except ValueError as e:
    return str(e)
  return None


def _plan_config(
    args: argparse.Namespace, profile: protocol.Profile
) -> dict[str, Any]:
  """Returns the `config` section the command line asks for."""
  dit_bf16 = args.dit_weights == DIT_WEIGHTS_BF16
  deviations = [DEVIATION_INPUT, DEVIATION_NOISE]
  if args.offload == OFFLOAD_NONE:
    deviations.append(DEVIATION_RESIDENCY)
  deviations += [DEVIATION_OUTPUT, DEVIATION_PROCESS]
  if dit_bf16:
    deviations.append(DEVIATION_DIT_BF16)
  if args.rope_table == ROPE_TABLE_BOUNDED:
    deviations.append(DEVIATION_ROPE_TABLE)
  return {
      'backend': result_lib.BACKEND_TORCH,
      'mode': args.mode,
      'variant': args.variant or None,
      'model': protocol.MODEL,
      'profile': profile.name,
      'frames': profile.frames,
      'height': profile.height,
      'width': profile.width,
      'lr_height': profile.lr_height,
      'lr_width': profile.lr_width,
      'steps': args.steps,
      'cfg_scale': CFG_SCALE,
      'batch': BATCH,
      'num_warmup': args.num_warmup,
      'num_timed': args.num_timed,
      'env_name': args.env_name,
      'cache_state': result_lib.CACHE_NONE,
      'precision': {
          'vae_encoder': 'bf16',
          'dit': (
              'bf16 weights, fp32 RoPE, bf16 autocast'
              if dit_bf16
              else 'fp32 weights, bf16 autocast'
          ),
          'vae_decoder': 'bf16',
      },
      'accelerator': {
          'vae_encoder': 'pytorch-eager',
          'dit': (
              'torch.compile' if args.mode == MODE_COMPILE else 'pytorch-eager'
          ),
          'vae_decoder': 'pytorch-eager',
      },
      'settings': {
          'offload': args.offload,
          'vae_posterior': args.vae_posterior,
          'dit_weights': args.dit_weights,
          'color_fix': args.color_fix,
          'rope_table': args.rope_table,
          'kernels': args.kernels,
          'attention_kernel': result_lib.UNKNOWN,
          'norm_kernel': result_lib.UNKNOWN,
      },
      'deviations': deviations,
  }


def _import_torch() -> Any:
  """Imports torch by name: the module does not depend on it otherwise."""
  return importlib.import_module('torch')


def _real_version(module_name: str, distribution: str) -> str | None:
  """Version of a kernel package, or None if it cannot be imported."""
  try:
    module = importlib.import_module(module_name)
  except ImportError:
    return None
  root = sys.modules.get(module_name.split('.')[0], module)
  version = getattr(root, '__version__', None)
  if version is None:
    try:
      version = importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
      version = result_lib.UNKNOWN
  return str(version)


def _segment_index(
    torch: Any,
    starts: Sequence[int],
    segments: Sequence[int],
    length: int,
    device: Any,
) -> Any:
  """Row indices `[segments, length]` of equally long packed segments."""
  first = torch.tensor([starts[segment] for segment in segments], device=device)
  return first[:, None] + torch.arange(length, device=device)[None, :]


@contextlib.contextmanager
def _timed_moves(
    modules: Sequence[Any],
    log: list[float] | None,
    recorder: timing_lib.StageRecorder,
) -> Iterator[None]:
  """Times every `.to()` call on `modules` and excludes it from stages."""
  if not modules:
    yield
    return
  sync = recorder.sync
  clock = recorder.clock

  def timed(original: Callable[..., Any]) -> Callable[..., Any]:
    def to(*args: Any, **kwargs: Any) -> Any:
      sync()
      start = clock()
      try:
        return original(*args, **kwargs)
      finally:
        sync()
        elapsed = clock() - start
        if log is not None:
          log.append(elapsed)
        if recorder.next_stage is not None:
          recorder.exclude(elapsed)

    return to

  saved: list[tuple[Any, bool, Any]] = []
  try:
    for module in modules:
      had_attribute = 'to' in vars(module)
      original = module.to
      module.to = timed(original)
      saved.append((module, had_attribute, original))
    yield
  finally:
    for module, had_attribute, original in reversed(saved):
      if had_attribute:
        module.to = original
      else:
        del module.to


@contextlib.contextmanager
def _mark_at_decode(
    runner: Any,
    recorder: timing_lib.StageRecorder,
    before_mark: Callable[[], None] | None = None,
) -> Iterator[None]:
  """Marks the `dit` border when the runner starts to decode.

  `runner.vae_decode` is replaced on the instance for the duration of the
  context: upstream's `inference` calls it once, right after the sampler.
  """
  had_attribute = 'vae_decode' in vars(runner)
  original = runner.vae_decode

  def vae_decode(*args: Any, **kwargs: Any) -> Any:
    if before_mark is not None:
      before_mark()
    recorder.mark('dit')
    return original(*args, **kwargs)

  runner.vae_decode = vae_decode
  try:
    yield
  finally:
    if had_attribute:
      runner.vae_decode = original
    else:
      del runner.vae_decode


def _free_port() -> int:
  """Returns a TCP port of the loopback interface that is free right now."""
  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.bind((MASTER_ADDR, 0))
    return s.getsockname()[1]


def _loaded_libs() -> list[str]:
  try:
    with open('/proc/self/maps', encoding='utf-8', errors='replace') as f:
      return read_loaded_libs(f.read())
  except OSError:
    return []


if __name__ == '__main__':
  sys.exit(main(capture_console=True))
