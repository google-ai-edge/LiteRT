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
"""Markdown report and number ledger of the FLUX text2image benchmark.

  report.py --results PATH [PATH]... [--compare PATH]...
            [--env_reports PATH]... --out report.md [--ledger report.json]
            [--hillclimb_ledger FILE] [--record_drops] [--include_informal]
            [--claim_text TEXT] [--claim_source TEXT]
  report.py --verify_ledger FILE [--source_ledger FILE]...

Reads every result.json below the --results paths (run directories written
by bench_torch.py and bench_litert.py; `attempts/` directories are skipped),
the compare__*.json files of compare_images.py and environment reports, and
writes one Markdown report.

A row of the report is a configuration: backend, mode, variant, model,
resolution, text length and environment. Its cold and warm runs are joined:
the steady-state numbers come from its latest formal run (a warm one if
there is one), the init times from each cache state. All formal runs of a
configuration are repeats of each other; if their end-to-end medians differ
by more than 3 % the row is marked UNSTABLE and kept out of the claim
section, because the GPU is shared. Runs that are not formal stay out of the
headline tables unless --include_informal is given. A result file that does
not validate is listed as rejected, never dropped.

Peak VRAM above idle is a device-wide figure. For a run that carries the
warning GPU_SHARED_MEMORY_CHANGED (other processes on the GPU moved by more
than 64 MiB while it ran) that figure is not trustworthy, so the report
prints the peak of the benchmark's own processes instead, marked
`(own process)`, and the VRAM table prints `not trustworthy` in place of the
above-idle figures of that run.

Every number in the report is first recorded in the ledger (--ledger,
default: the report path with a .json extension) with the file and JSON
pointer of each value it was computed from and the name of the formula, and
the tables are built from those entries. Formulas:

  identity             the source value
  ms_to_s              source / 1000
  ratio                first source / second source
  spread_pct           (max / min - 1) * 100 over the sources
  sum_median_ms_to_s   median over the timed images of the sum of `fields`
                       in each image (the source points at `/images`), / 1000
  ms_to_target         max(0, second source - first source / params.target)
  delta                first - second (or difference of two ratios, 4 sources)
  quoted               a figure quoted from the named document, not measured

Standard library only.

Exit status: 0 success, 2 usage, 3 an input cannot be read or is not what
its schema says, or an output cannot be written (nothing is written then).
"""

import argparse
from collections.abc import Callable, Iterable, Mapping, Sequence
import dataclasses
import hashlib
import json
import math
import os
import re
import statistics
import sys
import types
from typing import Any

from litert.vendors.nvidia.benchmark.text2image import t2i_protocol
from litert.vendors.nvidia.benchmark.text2image import t2i_result

LEDGER_SCHEMA = 't2i-bench-ledger/1'
COMPARE_SCHEMA = 't2i-bench-compare/1'
ENV_REPORT_SCHEMA = 't2i-env-report/1'
HILLCLIMB_SCHEMA = 't2i-hillclimb-ledger/1'
EXIT_OK = 0
EXIT_USAGE = 2
EXIT_FAILED = 3

DEFAULT_CLAIM_TEXT = (
    'the 2 to 3 times speedup over PyTorch eager that the owner cited for'
    ' torch-tensorrt-rtx'
)
DEFAULT_CLAIM_SOURCE = 'task owner'
# Formal runs of one configuration may differ by this much in their
# end-to-end median before the row is called unstable.
REPEAT_SPREAD_LIMIT_PCT = 3.0
TARGET_LOW = 2.0
TARGET_HIGH = 3.0
BAND_BELOW = 'below 2x'
BAND_WITHIN = '2x to 3x'
BAND_ABOVE = 'above 3x'
LEDGER_BAND_BELOW = 'below'
LEDGER_BAND_WITHIN = 'within'
LEDGER_BAND_ABOVE = 'above'
CROSS_MODEL_REFERENCE: Mapping[str, str] = types.MappingProxyType(
    {'bonsai-flux2': 'flux2-klein-4b'}
)
DROP_VARIANT = re.compile(r'drop(\d+)(?:[-_.][a-z0-9_.-]+)?')
_SHA256_RE = re.compile(r'^[0-9a-f]{64}$')
_HILLCLIMB_TOP_KEYS = ('schema', 'target', 'sources', 'references', 'drops')
_HILLCLIMB_SOURCE_KEYS = ('id', 'description', 'sha256')
_HILLCLIMB_REF_KEYS = (
    'id',
    'gpu',
    'model',
    'height',
    'width',
    'max_sequence_length',
    'backend',
    'mode',
    'env_name',
    'e2e_median_ms',
    'formula',
    'source',
    'source_section',
    'source_row',
    'source_column',
)
_HILLCLIMB_DROP_KEYS = (
    'drop',
    'row_id',
    'gpu',
    'model',
    'height',
    'width',
    'max_sequence_length',
    'backend',
    'mode',
    'variant',
    'env_name',
    'e2e_median_ms',
    'baseline',
    'speedup',
    'band',
    'ms_to_low',
    'ms_to_high',
    'status',
    'result_sha256',
    'recorded_utc',
    'formula',
    'source',
    'source_section',
    'source_row',
    'source_column',
)
_HILLCLIMB_BASELINE_KEYS = (
    'kind',
    'cross_model',
    'reference_id',
    'result_sha256',
    'e2e_median_ms',
)
_LEDGER_BANDS = (LEDGER_BAND_BELOW, LEDGER_BAND_WITHIN, LEDGER_BAND_ABOVE)
_DROP_STATUSES = ('ok', 'single_run')
_BASELINE_KINDS = ('measured', 'quoted')
_DROP_FORMULAS = ('recorded', 'quoted')
NO_EAGER = 'n/a (no eager row)'
NO_SPEEDUP_UNSTABLE = 'n/a (unstable)'
SINGLE_RUN = 'single run'
STATUS_UNSTABLE = 'UNSTABLE'
# Median SSIM against the eager row below which a row did not generate the
# benchmark's images. Unrelated pictures and noise score below it (the
# corrupt engine-cache runs: 0.05 to 0.20 per image); every valid
# configuration measured so far has a median of 0.64 or more.
IMAGE_MISMATCH_SSIM = 0.3
STATUS_IMAGE_MISMATCH = 'IMAGE MISMATCH'
NO_SPEEDUP_IMAGE_MISMATCH = 'n/a (image mismatch)'
STATUS_FAILED = 'FAILED'
DASH = '-'
UNKNOWN_GPU = 'unknown GPU'
NOT_APPLICABLE = 'n/a'
BENCH_FILES_NOT_RECORDED = 'not recorded'
OWN_PROCESS = '(own process)'
NOT_TRUSTWORTHY = 'not trustworthy'
WARNING_GPU_SHARED_MEMORY_CHANGED = 'GPU_SHARED_MEMORY_CHANGED'

FORMULA_IDENTITY = 'identity'
FORMULA_MS_TO_S = 'ms_to_s'
FORMULA_RATIO = 'ratio'
FORMULA_SPREAD_PCT = 'spread_pct'
FORMULA_SUM_MEDIAN_MS_TO_S = 'sum_median_ms_to_s'
FORMULA_MS_TO_TARGET = 'ms_to_target'
FORMULA_DELTA = 'delta'
FORMULA_QUOTED = 'quoted'

TORCH_TENSORRT_README = (
    'pytorch/TensorRT README.md at commit'
    ' ce53267382155bcfe82f99b37b48771cb7982454'
)
NVIDIA_README = 'TensorRT-RTX demo/flux2/README.md at commit cbffacf0'
# Figures of NVIDIA's README, in the order they are printed. (label, value,
# format, unit text).
NVIDIA_FIGURES = (
    ('end to end per image', 0.61, 's2', 's'),
    ('device memory after generation', 13.81, 's2', 'GiB'),
    ('torch.export', 2.18, 's2', 's'),
    ('torch_tensorrt.dynamo.compile', 34.53, 's2', 's'),
    ('JIT plus first execution, cold', 4.04, 's2', 's'),
    ('JIT plus first execution, warm', 0.30, 's2', 's'),
)
_TENSORRT_PACKAGES = ('tensorrt-rtx', 'tensorrt-rtx-cu12', 'tensorrt-rtx-cu13')
_INIT_PHASES = (
    'total_ms',
    'import_ms',
    'load_ms',
    'export_ms',
    'compile_ms',
    'jit_ms',
    'other_ms',
)
_VRAM_COLUMNS = (
    ('idle MiB', 'idle_mib'),
    ('peak MiB', 'peak_mib'),
    ('peak above idle MiB', 'peak_minus_idle_mib'),
    ('init above idle MiB', 'peak_init_minus_idle_mib'),
    ('generate above idle MiB', 'peak_generate_minus_idle_mib'),
    ('own process peak MiB', 'process_peak_mib'),
    ('others min MiB', 'others_min_mib'),
    ('others max MiB', 'others_max_mib'),
)
# Device-wide figures that include what other processes allocated meanwhile.
_ABOVE_IDLE_KEYS = (
    'peak_minus_idle_mib',
    'peak_init_minus_idle_mib',
    'peak_generate_minus_idle_mib',
)
_UNESCAPED_PIPE = re.compile(r'(?<!\\)\|')
_CACHE_ORDER = (
    t2i_result.CACHE_COLD,
    t2i_result.CACHE_WARM,
    t2i_result.CACHE_NONE,
)
_FORMATS = {
    's': '{:.3f}',
    's2': '{:.2f}',
    'ms': '{:.1f}',
    'mib': '{:.0f}',
    'x': '{:.2f}x',
    'signed_x': '{:+.2f}x',
    'db': '{:.2f}',
    'ssim': '{:.4f}',
    'pct': '{:.1f} %',
    'int': '{:d}',
}
_FIXED_CAVEATS = (
    (
        'Only the denoising transformer is accelerated in the `trt_*` modes of'
        ' the PyTorch side; text encoder, scheduler and VAE run in PyTorch'
        ' eager there. What LiteRT accelerates is in the accelerator rows of'
        ' the settings tables, as labelled for each run.'
    ),
    (
        'FLUX.2 klein: `eager` runs the original bf16 weights. `trt_demo` runs'
        " the FP8 checkpoint through NVIDIA's `demo/flux2` code (FP8 for the"
        ' quantized linears, other operations bf16). `trt_fp16` runs the'
        ' original weights through the same compile path without quantizers.'
        ' The LiteRT bundle has its own quantization; see the precision rows.'
    ),
    (
        "FLUX.2 klein: deviations from NVIDIA's demo on the PyTorch side: D1"
        ' model files come from local paths, nothing is downloaded; D2 images'
        " are generated by calling the demo object's pipeline with the shared"
        ' initial latents instead of its `infer()`; D3 the pipeline returns'
        ' tensors and the 8-bit conversion is timed separately; D4 for a text'
        ' length other than 512 the pipeline call defaults to that length while'
        ' the transformer is compiled; D5 at teardown, after all measurements,'
        " the runtime cache is detached with NVIDIA's"
        ' `configure_runtime_cache(..., None)` so that it is written before the'
        ' process ends.'
    ),
    (
        'End-to-end time is text encode plus denoising plus VAE decode, with'
        ' the GPU synchronised at each border; it excludes the conversion to an'
        ' 8-bit image, PNG encoding and disk. Statistics are over the timed'
        ' images; the warm-up images are excluded.'
    ),
    (
        'Peak VRAM above idle is the highest device-wide `memory.used` reported'
        ' by `nvidia-smi` during the run minus the median before the run loaded'
        ' anything. On a shared GPU it includes what other processes allocate'
        ' meanwhile; the VRAM tables therefore also give the peak of the'
        " benchmark's own process and the range of the other processes."
    ),
    (
        "Init times depend on the operating system's page cache, which the"
        ' benchmark does not reset.'
    ),
    (
        "NVIDIA's README figures were measured on another GPU and are context"
        ' only; compare ratios on the same GPU.'
    ),
    (
        'Whether a row generated the right images is checked only where a'
        ' compare file against the eager row is given (compare_images.py). A'
        ' row whose median SSIM against eager is below'
        f' {IMAGE_MISMATCH_SSIM:.2f} is marked {STATUS_IMAGE_MISMATCH}:'
        ' unrelated pictures and noise score below that value, quantized'
        ' models that follow the prompt score well above it. A dash in the'
        ' PSNR and SSIM columns means the images of that row were not'
        ' checked.'
    ),
)
_FLUX3_CAVEATS = (
    (
        'FLUX.3 image klein runs its own recipe: 16 denoising steps, no'
        ' guidance, scheduler shift 6.93, a text window of 80 tokens. A FLUX.3'
        ' image therefore costs four times as many transformer calls as a'
        ' FLUX.2 image; compare the two models per step, not per image.'
    ),
    (
        'FLUX.3: the prompt upsampler, a separate model that rewrites the'
        ' prompt, is removed. Images come from the raw prompts, so their'
        ' quality is below the intended use of the model. This is the same for'
        ' every backend and does not affect the comparison between them.'
    ),
    (
        'FLUX.3: the VAE runs in bf16. The model package names float32, which'
        ' does not fit beside the other models at 1024x1024 on a 24 GB GPU.'
    ),
    (
        "FLUX.3 eager_fp8 runs Black Forest Labs' fp8r transformer checkpoint"
        " in PyTorch through diffusers' BFLQuantizationConfig: FP8 weights with"
        ' one scale per output row, activations quantized per row at run time;'
        ' the fp8_kernel row of the settings table says whether'
        ' torch._scaled_mm was used.'
    ),
    (
        "FLUX.3 trt_fp16 is not NVIDIA's demo, which supports FLUX.2 only. The"
        ' benchmark exports and compiles the bf16 transformer itself, with the'
        " compile options, cache helpers and wrappers of NVIDIA's FLUX.2 demo"
        ' code (E1 to E3). Text encoder and VAE are moved to the CPU while the'
        ' engine is built and are on the GPU for every image.'
    ),
    (
        'FLUX.3 has no FP8 TensorRT row: the fp8r checkpoint has no static'
        ' activation scales, which a TensorRT FP8 engine needs, and NVIDIA'
        ' publishes no FLUX.3 demo.'
    ),
)


class InputError(Exception):
  """The report cannot be produced from the given inputs."""


def band(ratio: float) -> str:
  """Classifies an unrounded speedup ratio against the 2x to 3x target band.

  Args:
    ratio: Unrounded speedup ratio (`baseline_ms / row_ms`).

  Returns:
    'below 2x' if `ratio < 2.0`, '2x to 3x' if `2.0 <= ratio <= 3.0`, else
    'above 3x'.
  """
  if ratio < TARGET_LOW:
    return BAND_BELOW
  if ratio <= TARGET_HIGH:
    return BAND_WITHIN
  return BAND_ABOVE


def drop_number(variant: str | None) -> int | None:
  """Returns the drop number N >= 1 of a `drop<N>[...]` variant, else None."""
  if not variant:
    return None
  match = DROP_VARIANT.fullmatch(variant)
  if not match:
    return None
  number = int(match.group(1))
  return number if number >= 1 else None


def ledger_band(
    ratio: float, low: float = TARGET_LOW, high: float = TARGET_HIGH
) -> str:
  """Returns 'below', 'within', or 'above' for a hill-climb ledger drop."""
  if ratio < low:
    return LEDGER_BAND_BELOW
  if ratio <= high:
    return LEDGER_BAND_WITHIN
  return LEDGER_BAND_ABOVE


def serialize_hillclimb_ledger(ledger: Mapping[str, Any]) -> str:
  """Returns canonical JSON text for a `t2i-hillclimb-ledger/1` file."""
  return json.dumps(ledger, indent=2, sort_keys=True, allow_nan=False) + '\n'


def verify_hillclimb_ledger_document(
    document: Any, path: str = '<ledger>'
) -> None:
  """Checks all structural, arithmetic and hygiene rules of a hill-climb ledger.

  Args:
    document: Parsed JSON object.
    path: Path used in error messages.

  Raises:
    InputError: Naming `path`, the entry and the field for the first finding.
  """
  if not isinstance(document, dict):
    raise InputError(f'{path}: top level is not an object')
  if document.get('schema') != HILLCLIMB_SCHEMA:
    raise InputError(
        f'{path}: schema is {document.get("schema")!r}, expected'
        f' {HILLCLIMB_SCHEMA!r}'
    )
  for key in _HILLCLIMB_TOP_KEYS:
    if key not in document:
      raise InputError(f'{path}: missing key {key}')
  target = document['target']
  if not isinstance(target, dict):
    raise InputError(f'{path}: target is not an object')
  for key in ('low', 'high'):
    if key not in target:
      raise InputError(f'{path}: target: missing key {key}')
    if not _is_positive_number(target[key]):
      raise InputError(
          f'{path}: target.{key} is {target[key]!r}, expected a positive number'
      )
  low = float(target['low'])
  high = float(target['high'])
  if low >= high:
    raise InputError(
        f'{path}: target.low ({low}) must be less than target.high ({high})'
    )
  sources = document['sources']
  if not isinstance(sources, list):
    raise InputError(f'{path}: sources is not a list')
  sources_by_id: dict[str, dict[str, Any]] = {}
  for idx, src in enumerate(sources):
    if not isinstance(src, dict):
      raise InputError(f'{path}: sources[{idx}]: not an object')
    src_label = (
        src['id']
        if isinstance(src.get('id'), str) and src['id']
        else f'sources[{idx}]'
    )
    for key in _HILLCLIMB_SOURCE_KEYS:
      if key not in src:
        raise InputError(f'{path}: source {src_label}: missing key {key}')
    if not _is_non_empty_str(src['id']):
      raise InputError(
          f'{path}: source {src_label}: id must be a non-empty string'
      )
    if not _is_non_empty_str(src['description']):
      raise InputError(
          f'{path}: source {src_label}: description must be a non-empty string'
      )
    if not _is_sha256(src['sha256']):
      raise InputError(
          f'{path}: source {src_label}: sha256 must be 64 lower-case hex digits'
      )
    if src['id'] in sources_by_id:
      raise InputError(f'{path}: source {src["id"]}: duplicate id')
    sources_by_id[src['id']] = src

  references = document['references']
  if not isinstance(references, list):
    raise InputError(f'{path}: references is not a list')
  refs_by_id: dict[str, dict[str, Any]] = {}
  prev_ref_id: str | None = None
  for idx, ref in enumerate(references):
    if not isinstance(ref, dict):
      raise InputError(f'{path}: references[{idx}]: not an object')
    ref_label = (
        ref['id']
        if isinstance(ref.get('id'), str) and ref['id']
        else f'references[{idx}]'
    )
    for key in _HILLCLIMB_REF_KEYS:
      if key not in ref:
        raise InputError(f'{path}: reference {ref_label}: missing key {key}')
    for key in ('id', 'model', 'backend', 'mode', 'env_name'):
      if not _is_non_empty_str(ref[key]):
        raise InputError(
            f'{path}: reference {ref_label}: {key} must be a non-empty string'
        )
    if ref['gpu'] is not None and not _is_non_empty_str(ref['gpu']):
      raise InputError(
          f'{path}: reference {ref_label}: gpu must be a non-empty string or'
          ' null'
      )
    for key in ('height', 'width', 'max_sequence_length'):
      if not _is_positive_int(ref[key]):
        raise InputError(
            f'{path}: reference {ref_label}: {key} must be a positive integer'
        )
    if not _is_positive_number(ref['e2e_median_ms']):
      raise InputError(
          f'{path}: reference {ref_label}: e2e_median_ms must be a positive'
          ' finite number'
      )
    if ref['formula'] != FORMULA_QUOTED:
      raise InputError(
          f'{path}: reference {ref_label}: formula is {ref["formula"]!r},'
          f' expected {FORMULA_QUOTED!r}'
      )
    if (
        not _is_non_empty_str(ref['source'])
        or ref['source'] not in sources_by_id
    ):
      raise InputError(
          f'{path}: reference {ref_label}: source {ref["source"]!r} is not'
          ' listed in sources'
      )
    for key in ('source_section', 'source_row', 'source_column'):
      if not _is_non_empty_str(ref[key]):
        raise InputError(
            f'{path}: reference {ref_label}: {key} must be a non-empty string'
        )
    ref_id = ref['id']
    if ref_id in refs_by_id:
      raise InputError(f'{path}: reference {ref_id}: duplicate id')
    if prev_ref_id is not None and ref_id < prev_ref_id:
      raise InputError(
          f'{path}: reference {ref_id}: references are out of order by id'
      )
    prev_ref_id = ref_id
    refs_by_id[ref_id] = ref

  drops = document['drops']
  if not isinstance(drops, list):
    raise InputError(f'{path}: drops is not a list')
  seen_drops: set[tuple[str, str]] = set()
  prev_drop_key: tuple[str, int, int, int, int, str, str] | None = None
  for idx, drop in enumerate(drops):
    if not isinstance(drop, dict):
      raise InputError(f'{path}: drops[{idx}]: not an object')
    drop_label = (
        drop['row_id']
        if isinstance(drop.get('row_id'), str) and drop['row_id']
        else f'drops[{idx}]'
    )
    for key in _HILLCLIMB_DROP_KEYS:
      if key not in drop:
        raise InputError(f'{path}: drop {drop_label}: missing key {key}')
    for key in ('drop', 'height', 'width', 'max_sequence_length'):
      if not _is_positive_int(drop[key]):
        raise InputError(
            f'{path}: drop {drop_label}: {key} must be a positive integer'
        )
    for key in ('row_id', 'gpu', 'model', 'backend', 'mode', 'env_name'):
      if not _is_non_empty_str(drop[key]):
        raise InputError(
            f'{path}: drop {drop_label}: {key} must be a non-empty string'
        )
    if drop['variant'] is not None and not isinstance(drop['variant'], str):
      raise InputError(
          f'{path}: drop {drop_label}: variant must be a string or null'
      )
    if not _is_positive_number(drop['e2e_median_ms']):
      raise InputError(
          f'{path}: drop {drop_label}: e2e_median_ms must be a positive finite'
          ' number'
      )
    if drop['status'] not in _DROP_STATUSES:
      raise InputError(
          f'{path}: drop {drop_label}: status is {drop["status"]!r}, expected'
          f' one of {list(_DROP_STATUSES)}'
      )
    base = drop['baseline']
    if not isinstance(base, dict):
      raise InputError(f'{path}: drop {drop_label}: baseline is not an object')
    for key in _HILLCLIMB_BASELINE_KEYS:
      if key not in base:
        raise InputError(
            f'{path}: drop {drop_label}: missing key baseline.{key}'
        )
    if base['kind'] not in _BASELINE_KINDS:
      raise InputError(
          f'{path}: drop {drop_label}: baseline.kind is {base["kind"]!r},'
          f' expected one of {list(_BASELINE_KINDS)}'
      )
    if not isinstance(base['cross_model'], bool):
      raise InputError(
          f'{path}: drop {drop_label}: baseline.cross_model must be a boolean'
      )
    if not _is_positive_number(base['e2e_median_ms']):
      raise InputError(
          f'{path}: drop {drop_label}: baseline.e2e_median_ms must be a'
          ' positive finite number'
      )
    has_ref = base['reference_id'] is not None
    has_sha = base['result_sha256'] is not None
    if has_ref == has_sha:
      raise InputError(
          f'{path}: drop {drop_label}: exactly one of baseline.reference_id'
          ' and baseline.result_sha256 must be set'
      )
    if base['kind'] == 'quoted' and not has_ref:
      raise InputError(
          f'{path}: drop {drop_label}: quoted baseline requires'
          ' baseline.reference_id'
      )
    if base['kind'] == 'measured' and not has_sha:
      raise InputError(
          f'{path}: drop {drop_label}: measured baseline requires'
          ' baseline.result_sha256'
      )
    if has_ref:
      if not _is_non_empty_str(base['reference_id']):
        raise InputError(
            f'{path}: drop {drop_label}: baseline.reference_id must be a'
            ' non-empty string'
        )
      ref_entry = refs_by_id.get(base['reference_id'])
      if ref_entry is None:
        raise InputError(
            f'{path}: drop {drop_label}: baseline.reference_id'
            f' {base["reference_id"]!r} names no reference'
        )
      if (
          abs(float(base['e2e_median_ms']) - float(ref_entry['e2e_median_ms']))
          > 1e-6
      ):
        raise InputError(
            f'{path}: drop {drop_label}: baseline.e2e_median_ms'
            f' ({base["e2e_median_ms"]}) differs from reference'
            f' {base["reference_id"]!r} ({ref_entry["e2e_median_ms"]})'
        )
    if has_sha and not _is_sha256(base['result_sha256']):
      raise InputError(
          f'{path}: drop {drop_label}: baseline.result_sha256 must be 64'
          ' lower-case hex digits'
      )
    e2e_ms = float(drop['e2e_median_ms'])
    base_ms = float(base['e2e_median_ms'])
    if not _is_positive_number(drop['speedup']):
      raise InputError(
          f'{path}: drop {drop_label}: speedup must be a positive finite number'
      )
    expected_speedup = base_ms / e2e_ms
    if not math.isclose(
        float(drop['speedup']), expected_speedup, rel_tol=1e-9, abs_tol=0.0
    ):
      raise InputError(
          f'{path}: drop {drop_label}: speedup {drop["speedup"]} disagrees with'
          f' baseline/e2e ({expected_speedup})'
      )
    if drop['band'] not in _LEDGER_BANDS:
      raise InputError(
          f'{path}: drop {drop_label}: band is {drop["band"]!r}, expected one'
          f' of {list(_LEDGER_BANDS)}'
      )
    expected_band = ledger_band(float(drop['speedup']), low, high)
    if drop['band'] != expected_band:
      raise InputError(
          f'{path}: drop {drop_label}: band is {drop["band"]!r}, expected'
          f' {expected_band!r} for speedup {drop["speedup"]}'
      )
    expected_low = max(0.0, e2e_ms - base_ms / low)
    expected_high = max(0.0, e2e_ms - base_ms / high)
    if not _is_non_negative_number(drop['ms_to_low']) or (
        abs(float(drop['ms_to_low']) - expected_low) > 1e-6
    ):
      raise InputError(
          f'{path}: drop {drop_label}: ms_to_low {drop["ms_to_low"]!r}'
          f' disagrees with expected {expected_low}'
      )
    if not _is_non_negative_number(drop['ms_to_high']) or (
        abs(float(drop['ms_to_high']) - expected_high) > 1e-6
    ):
      raise InputError(
          f'{path}: drop {drop_label}: ms_to_high {drop["ms_to_high"]!r}'
          f' disagrees with expected {expected_high}'
      )
    formula = drop['formula']
    if formula == FORMULA_QUOTED:
      if (
          not _is_non_empty_str(drop['source'])
          or drop['source'] not in sources_by_id
      ):
        raise InputError(
            f'{path}: drop {drop_label}: source {drop["source"]!r} is not'
            ' listed in sources'
        )
      for key in ('source_section', 'source_row', 'source_column'):
        if not _is_non_empty_str(drop[key]):
          raise InputError(
              f'{path}: drop {drop_label}: {key} must be a non-empty string'
          )
      if drop['result_sha256'] is not None:
        raise InputError(
            f'{path}: drop {drop_label}: quoted drop must have null'
            ' result_sha256'
        )
      if drop['recorded_utc'] is not None:
        raise InputError(
            f'{path}: drop {drop_label}: quoted drop must have null'
            ' recorded_utc'
        )
    elif formula == 'recorded':
      if not _is_sha256(drop['result_sha256']):
        raise InputError(
            f'{path}: drop {drop_label}: recorded drop requires 64-hex'
            ' result_sha256'
        )
      if not _is_non_empty_str(drop['recorded_utc']):
        raise InputError(
            f'{path}: drop {drop_label}: recorded drop requires non-empty'
            ' recorded_utc'
        )
      for key in ('source', 'source_section', 'source_row', 'source_column'):
        if drop[key] is not None:
          raise InputError(
              f'{path}: drop {drop_label}: recorded drop must have null {key}'
          )
    else:
      raise InputError(
          f'{path}: drop {drop_label}: formula is {formula!r}, expected one of'
          f' {list(_DROP_FORMULAS)}'
      )
    drop_identity = (drop['row_id'], drop['gpu'])
    if drop_identity in seen_drops:
      raise InputError(
          f'{path}: drop {drop_label}: duplicate (row_id, gpu) {drop_identity}'
      )
    seen_drops.add(drop_identity)
    sort_key = _drop_sort_key(drop)
    if prev_drop_key is not None and sort_key < prev_drop_key:
      raise InputError(
          f'{path}: drop {drop_label}: drops are out of order'
      )
    prev_drop_key = sort_key

  forbidden = _find_forbidden_path(document, '')
  if forbidden is not None:
    raise InputError(f'{path}: {forbidden}')


def _reject_json_constant(name: str) -> Any:
  """`parse_constant` of `json.loads` that refuses NaN and Infinity."""
  raise ValueError(f'{name} is not a JSON value')


def _finite_json_float(text: str) -> float:
  """`parse_float` of `json.loads` that refuses literals like 1e999."""
  value = float(text)
  if not math.isfinite(value):
    raise ValueError(f'{text} is beyond the range of a float')
  return value


def _loads_strict_json(text: str) -> Any:
  """Parses strict JSON, refusing NaN, Infinity and overflowing floats."""
  return json.loads(
      text,
      parse_constant=_reject_json_constant,
      parse_float=_finite_json_float,
  )


def verify_hillclimb_ledger(
    path: str, source_ledgers: Sequence[str] = ()
) -> tuple[dict[str, Any], int]:
  """Loads and verifies a hill-climb ledger, optionally against source ledgers.

  Args:
    path: Path to the `t2i-hillclimb-ledger/1` file.
    source_ledgers: Optional `t2i-bench-ledger/1` files to cross-check quoted
      entries against.

  Returns:
    `(document, quoted_checked)`.

  Raises:
    InputError: Naming `path`, the entry and the field for the first finding.
  """
  try:
    with open(path, encoding='utf-8') as f:
      document = _loads_strict_json(f.read())
  except (OSError, ValueError) as e:
    raise InputError(f'{path}: cannot read: {e}') from e
  verify_hillclimb_ledger_document(document, path)
  if not source_ledgers:
    return document, 0
  sources_by_sha: dict[str, set[str]] = {}
  for src in document['sources']:
    sources_by_sha.setdefault(src['sha256'], set()).add(src['id'])
  checked: set[tuple[str, int]] = set()
  for source_path in source_ledgers:
    try:
      digest = t2i_protocol.sha256_file(source_path)
      with open(source_path, encoding='utf-8') as f:
        source_doc = _loads_strict_json(f.read())
    except (OSError, ValueError) as e:
      raise InputError(
          f'{path}: source_ledger {source_path}: cannot read: {e}'
      ) from e
    source_ids = sources_by_sha.get(digest)
    if not source_ids:
      raise InputError(
          f'{path}: source_ledger {source_path}: sha256 {digest} is not listed'
          ' in sources'
      )
    if (
        not isinstance(source_doc, dict)
        or source_doc.get('schema') != LEDGER_SCHEMA
        or not isinstance(source_doc.get('entries'), list)
    ):
      raise InputError(
          f'{path}: source_ledger {source_path}: not a {LEDGER_SCHEMA} file'
      )
    lookup: dict[tuple[str, str, str], list[Any]] = {}
    for entry in source_doc['entries']:
      if isinstance(entry, dict):
        key = (
            entry.get('section', ''),
            entry.get('row', ''),
            entry.get('column', ''),
        )
        lookup.setdefault(key, []).append(entry.get('value'))
    for kind, items in (
        ('reference', document['references']),
        ('drop', document['drops']),
    ):
      for idx, item in enumerate(items):
        if (
            item['formula'] != FORMULA_QUOTED
            or item['source'] not in source_ids
        ):
          continue
        label = item['id'] if kind == 'reference' else item['row_id']
        key = (
            item['source_section'],
            item['source_row'],
            item['source_column'],
        )
        matches = lookup.get(key, [])
        if not matches:
          raise InputError(
              f'{path}: {kind} {label}: source entry {key!r} not found in'
              f' {source_path}'
          )
        expected_ms = float(item['e2e_median_ms'])
        if not any(
            _is_finite_number(v)
            and abs(expected_ms - float(v) * 1000.0) <= 1e-6
            for v in matches
        ):
          actual_ms = (
              float(matches[0]) * 1000.0
              if _is_finite_number(matches[0])
              else matches[0]
          )
          raise InputError(
              f'{path}: {kind} {label}: e2e_median_ms ({expected_ms})'
              f' disagrees with source ledger value ({actual_ms})'
          )
        checked.add((kind, idx))
  return document, len(checked)


@dataclasses.dataclass(frozen=True)
class RunRecord:
  """One valid result file.

  Attributes:
    path: Absolute path of the `result.json`.
    sha256: sha256 of the file.
    result: The validated result.
  """

  path: str
  sha256: str
  result: Mapping[str, Any]

  @property
  def config(self) -> Mapping[str, Any]:
    """The `config` section."""
    return self.result['config']

  @property
  def config_id(self) -> str:
    """Configuration id including the cache state."""
    return self.result['run']['config_id']

  @property
  def row_id(self) -> str:
    """Configuration id without the cache state."""
    return t2i_result.cache_owner(self.config_id)

  @property
  def gpu(self) -> str:
    """Name of the GPU the run used."""
    return self.result['gpu']['name'] or UNKNOWN_GPU

  @property
  def ok(self) -> bool:
    """Whether the run succeeded."""
    return self.result['status'] == t2i_result.STATUS_OK

  @property
  def formal(self) -> bool:
    """Whether the run succeeded and followed the formal protocol."""
    return self.ok and bool(self.result['summary']['formal'])

  @property
  def cache_state(self) -> str:
    """'cold', 'warm' or 'none'."""
    return self.config['cache_state']

  @property
  def finished(self) -> str:
    """Finish time of the run, or of its start if it never finished."""
    run = self.result['run']
    return run['finished_utc'] or run['started_utc'] or ''

  @property
  def e2e_median_ms(self) -> float | None:
    """Median end-to-end time of the timed images, or None without any."""
    e2e = self.result['summary']['e2e_ms']
    return None if e2e is None else e2e['median']

  def sort_key(self) -> tuple[str, str]:
    """Orders runs by finish time, then path."""
    return (self.finished, self.path)


@dataclasses.dataclass
class Row:
  """A configuration on one GPU, and its runs: a row of the report.

  Attributes:
    gpu: Name of the GPU.
    row_id: Configuration id without the cache state.
    runs: All valid runs of the configuration on that GPU, oldest first.
    include_informal: Whether informal runs may supply the numbers.
  """

  gpu: str
  row_id: str
  runs: list[RunRecord]
  include_informal: bool

  @property
  def name(self) -> str:
    """Name of the row in the ledger: configuration and GPU."""
    return f'{self.row_id} on {self.gpu}'

  @property
  def usable(self) -> list[RunRecord]:
    """Successful runs that may supply numbers, oldest first."""
    return [
        run
        for run in self.runs
        if run.formal or (self.include_informal and run.ok)
    ]

  @property
  def formal_runs(self) -> list[RunRecord]:
    """Successful formal runs, oldest first: repeats of each other."""
    return [run for run in self.runs if run.formal]

  @property
  def steady(self) -> RunRecord | None:
    """The run that supplies the steady-state numbers, or None.

    The latest usable warm run; without one, the latest usable run.
    """
    usable = self.usable
    warm = [r for r in usable if r.cache_state == t2i_result.CACHE_WARM]
    candidates = warm or usable
    return candidates[-1] if candidates else None

  @property
  def latest(self) -> RunRecord:
    """The newest run of the configuration, whatever its outcome."""
    return self.runs[-1]

  @property
  def representative(self) -> RunRecord:
    """The run that describes the configuration: steady, else the newest."""
    return self.steady or self.latest

  def latest_usable(self, cache_state: str) -> RunRecord | None:
    """The newest usable run in a cache state, or None."""
    matching = [r for r in self.usable if r.cache_state == cache_state]
    return matching[-1] if matching else None

  @property
  def label(self) -> str:
    """Short name of the row inside the table of its resolution."""
    config = self.representative.config
    name = f'{config["backend"]} {config["mode"]}'
    if config['variant']:
      name += f' {config["variant"]}'
    return f'{name} [{config["env_name"]}]'

  @property
  def is_eager(self) -> bool:
    """Whether this is a PyTorch eager row."""
    config = self.representative.config
    return (
        config['backend'] == t2i_result.BACKEND_TORCH
        and config['mode'] == 'eager'
    )

  @property
  def spread_pct(self) -> float | None:
    """Spread of the formal runs' medians in percent; None below 2 runs."""
    medians = [
        run.e2e_median_ms
        for run in self.formal_runs
        if run.e2e_median_ms is not None
    ]
    if len(medians) < 2 or min(medians) <= 0:
      return None
    return (max(medians) / min(medians) - 1.0) * 100.0

  @property
  def unstable(self) -> bool:
    """Whether the formal runs disagree by more than the limit."""
    spread = self.spread_pct
    return spread is not None and spread > REPEAT_SPREAD_LIMIT_PCT

  @property
  def status(self) -> str:
    """Status cell of the row."""
    steady = self.steady
    if steady is None:
      latest = self.latest
      if latest.ok:
        violations = ', '.join(latest.result['summary']['violations'])
        return f'informal ({violations})'
      return (
          f'{STATUS_FAILED}: {_first_line(latest.result["error"]["message"])}'
      )
    if self.unstable:
      return STATUS_UNSTABLE
    if not steady.formal:
      violations = ', '.join(steady.result['summary']['violations'])
      return f'informal ({violations})'
    return 'ok'


@dataclasses.dataclass(frozen=True)
class _HillClimbBaseline:
  """Baseline a hill-climb row is scored against."""

  label: str
  kind: str
  cross_model: bool
  source: tuple[str, str]
  e2e_median_ms: float
  baseline_row: Row | None = None
  reference_id: str | None = None
  result_sha256: str | None = None


@dataclasses.dataclass(frozen=True)
class _HillClimbItem:
  """One row of a hill-climb table, from the results or from a ledger."""

  drop: int | None
  label: str
  ledger_row: str
  row_source: tuple[str, str]
  e2e_median_ms: float | None
  baseline: _HillClimbBaseline | None
  status: str
  mismatch: bool
  unstable: bool


class Ledger:
  """Records every number of the report with its sources and formula."""

  def __init__(self, documents: Mapping[str, Any]):
    """Initializes the instance.

    Args:
      documents: The parsed JSON documents numbers may come from, by path.
    """
    self._documents = documents
    self.entries: list[dict[str, Any]] = []

  def cell(
      self,
      section: str,
      row: str,
      column: str,
      sources: Sequence[tuple[str, str]],
      formula: str,
      number_format: str,
      fields: Sequence[str] = (),
      params: Mapping[str, Any] | None = None,
  ) -> str:
    """Computes a number, records it, and returns its text.

    Args:
      section: Section of the report the number is printed in.
      row: Row the number belongs to.
      column: Column or name of the number.
      sources: `(path, JSON pointer)` of each value the number comes from.
      formula: Name of the formula (see the module docstring).
      number_format: Key of the number format.
      fields: For `sum_median_ms_to_s`, the image fields that are summed.
      params: Optional formula parameters (e.g. `{"target": 2.0}`).

    Returns:
      The formatted number, or '-' if a source value is null (nothing is
      recorded then).
    """
    values = [
        resolve_pointer(self._documents[path], pointer)
        for path, pointer in sources
    ]
    if any(value is None for value in values):
      return DASH
    value = _apply_formula(formula, values, fields, params)
    if value is None:
      return DASH
    text = _FORMATS[number_format].format(value)
    entry: dict[str, Any] = {
        'section': section,
        'row': row,
        'column': column,
        'text': text,
        'value': value,
        'sources': [
            {'path': path, 'pointer': pointer} for path, pointer in sources
        ],
        'formula': formula,
    }
    if fields:
      entry['fields'] = list(fields)
    if params:
      entry['params'] = dict(params)
    self.entries.append(entry)
    return text

  def quoted(
      self,
      section: str,
      row: str,
      column: str,
      value: float,
      document: str,
      number_format: str,
  ) -> str:
    """Records a figure quoted from a document; returns its text."""
    text = _FORMATS[number_format].format(value)
    self.entries.append({
        'section': section,
        'row': row,
        'column': column,
        'text': text,
        'value': value,
        'sources': [{'path': document, 'pointer': None}],
        'formula': FORMULA_QUOTED,
    })
    return text


def resolve_pointer(document: Any, pointer: str) -> Any:
  """Returns the value a JSON pointer (RFC 6901) names in a document.

  Args:
    document: The parsed JSON document.
    pointer: The pointer, for example '/summary/e2e_ms/median'; '' is the
      document itself.

  Raises:
    InputError: If the pointer does not exist in the document.
  """
  value = document
  if not pointer:
    return value
  for token in pointer.split('/')[1:]:
    token = token.replace('~1', '/').replace('~0', '~')
    try:
      value = value[int(token)] if isinstance(value, list) else value[token]
    except (KeyError, IndexError, ValueError, TypeError) as e:
      raise InputError(f'pointer {pointer!r} does not exist') from e
  return value


def find_result_files(paths: Iterable[str]) -> list[str]:
  """Finds the `result.json` files below paths, skipping `attempts/`.

  Args:
    paths: Run directories, directories of them, or result files.

  Returns:
    The absolute paths, sorted.

  Raises:
    InputError: If a path does not exist.
  """
  found = set()
  for path in paths:
    if os.path.isfile(path):
      found.add(os.path.abspath(path))
      continue
    if not os.path.isdir(path):
      raise InputError(f'{path}: no such file or directory')
    for root, directory_names, file_names in os.walk(path):
      directory_names[:] = sorted(
          name for name in directory_names if name != t2i_result.ATTEMPTS_DIR
      )
      if t2i_result.RESULT_NAME in file_names:
        found.add(os.path.abspath(os.path.join(root, t2i_result.RESULT_NAME)))
  return sorted(found)


def find_json_files(paths: Iterable[str], prefix: str) -> list[str]:
  """Finds JSON files given directly or by name prefix below directories.

  Args:
    paths: Files, or directories searched recursively.
    prefix: Name prefix of the files wanted inside directories.

  Returns:
    The absolute paths, sorted.

  Raises:
    InputError: If a path does not exist.
  """
  found = set()
  for path in paths:
    if os.path.isfile(path):
      found.add(os.path.abspath(path))
      continue
    if not os.path.isdir(path):
      raise InputError(f'{path}: no such file or directory')
    for root, _, file_names in os.walk(path):
      for name in file_names:
        if name.startswith(prefix) and name.endswith('.json'):
          found.add(os.path.abspath(os.path.join(root, name)))
  return sorted(found)


class Report:
  """Builds the Markdown text and the ledger from loaded inputs."""

  def __init__(
      self,
      runs: Sequence[RunRecord],
      rejected: Sequence[tuple[str, str]],
      compares: Mapping[str, Mapping[str, Any]],
      env_reports: Mapping[str, Mapping[str, Any]],
      include_informal: bool,
      claim_text: str,
      claim_source: str,
      created_utc: str,
      inputs: Mapping[str, Sequence[str]],
      hillclimb_ledger_path: str | None = None,
      hillclimb_ledger: Mapping[str, Any] | None = None,
      hillclimb_ledger_sha256: str | None = None,
  ):
    """Initializes the instance.

    Args:
      runs: The valid results.
      rejected: `(path, findings)` of result files that did not validate.
      compares: Compare documents by path.
      env_reports: Environment reports by path.
      include_informal: Let informal runs supply numbers.
      claim_text: The claim the measured speedups are set against.
      claim_source: Who made the claim.
      created_utc: Generation time.
      inputs: The command-line paths, by option name.
      hillclimb_ledger_path: Path of `--hillclimb_ledger`, if given.
      hillclimb_ledger: Verified `t2i-hillclimb-ledger/1` document, if given.
      hillclimb_ledger_sha256: Precomputed sha256 when recording drops.
    """
    self._runs = sorted(runs, key=RunRecord.sort_key)
    self._rejected = rejected
    self._compares = compares
    self._env_reports = env_reports
    self._include_informal = include_informal
    self._claim_text = claim_text
    self._claim_source = claim_source
    self._created_utc = created_utc
    self._inputs = inputs
    self._hillclimb_ledger_path = hillclimb_ledger_path
    self._hillclimb_ledger = hillclimb_ledger
    self._hillclimb_ledger_sha256 = hillclimb_ledger_sha256
    documents: dict[str, Any] = {run.path: run.result for run in self._runs}
    documents.update(compares)
    if hillclimb_ledger_path is not None and hillclimb_ledger is not None:
      documents[hillclimb_ledger_path] = hillclimb_ledger
    self.ledger = Ledger(documents)
    by_row: dict[tuple[str, str], list[RunRecord]] = {}
    for run in self._runs:
      by_row.setdefault((run.gpu, run.row_id), []).append(run)
    self._rows = [
        Row(gpu, row_id, by_row[(gpu, row_id)], include_informal)
        for gpu, row_id in sorted(by_row)
    ]
    self._lines: list[str] = []

  def build(self) -> str:
    """Returns the Markdown text; fills the ledger on the way."""
    self._header()
    for group, rows in self._groups():
      self._headline_table(group, rows)
    self._claim_section()
    self._hillclimb_section()
    for group, rows in self._groups():
      self._settings_table(group, rows)
    self._software_section()
    self._init_table()
    self._vram_table()
    self._agreement_table()
    self._repeats_table()
    self._rejected_section()
    self._caveats()
    self._sources()
    return '\n'.join(self._lines) + '\n'

  def ledger_document(self) -> dict[str, Any]:
    """Returns the ledger as a `t2i-bench-ledger/1` document."""
    return {
        'schema': LEDGER_SCHEMA,
        'created_utc': self._created_utc,
        'formulas': {
            FORMULA_IDENTITY: 'the source value',
            FORMULA_MS_TO_S: 'source / 1000',
            FORMULA_RATIO: 'first source / second source',
            FORMULA_SPREAD_PCT: '(max / min - 1) * 100 over the sources',
            FORMULA_SUM_MEDIAN_MS_TO_S: (
                'median over the images with kind "timed" of the sum of'
                ' `fields` in each image (the source points at /images),'
                ' / 1000'
            ),
            FORMULA_MS_TO_TARGET: (
                'max(0, second source - first source / params.target)'
            ),
            FORMULA_DELTA: (
                'first - second (2 sources) or (src0 / src1) - (src2 / src3)'
                ' (4 sources: speedup difference)'
            ),
            FORMULA_QUOTED: (
                'a figure quoted from the named document, not measured'
            ),
        },
        'entries': self.ledger.entries,
    }

  # Grouping.

  def _group_key(self, row: Row) -> tuple[str, str, int, int, int]:
    result = row.representative.result
    config = result['config']
    return (
        row.gpu,
        config['model'],
        config['height'],
        config['width'],
        config['max_sequence_length'],
    )

  def _groups(self) -> list[tuple[tuple[str, str, int, int, int], list[Row]]]:
    groups: dict[tuple[str, str, int, int, int], list[Row]] = {}
    for row in self._rows:
      groups.setdefault(self._group_key(row), []).append(row)
    return [(key, groups[key]) for key in sorted(groups)]

  def _shown(self, rows: Sequence[Row]) -> list[Row]:
    """Rows that appear in a headline table."""
    shown = []
    for row in rows:
      informal_only = row.steady is None and row.latest.ok
      if not informal_only:
        shown.append(row)
    return shown

  def _eager_baseline(self, row: Row, rows: Sequence[Row]) -> Row | None:
    """The eager row a row is compared with: same environment preferred."""
    candidates = [r for r in rows if r.is_eager and r.steady is not None]
    if not candidates:
      return None
    env_name = row.representative.config['env_name']
    same_env = [
        r for r in candidates if r.representative.config['env_name'] == env_name
    ]
    plain = [
        r
        for r in same_env or candidates
        if not r.representative.config['variant']
    ]
    return (plain or same_env or candidates)[0]

  # Sections.

  def _header(self) -> None:
    formal = sum(1 for run in self._runs if run.formal)
    informal = sum(1 for run in self._runs if run.ok and not run.formal)
    failed = sum(1 for run in self._runs if not run.ok)
    self._lines += [
        '# FLUX text2image benchmark report',
        '',
        f'Generated: {self._created_utc}',
        '',
        f'- Results: {_code_list(self._inputs["results"])}',
        f'- Compare files: {_code_list(self._inputs["compare"])}',
        f'- Environment reports: {_code_list(self._inputs["env_reports"])}',
        (
            f'- Runs: {formal} formal, {informal} informal, {failed} failed,'
            f' {len(self._rejected)} rejected'
        ),
        '- Informal runs supply numbers: '
        + ('yes (`--include_informal`)' if self._include_informal else 'no'),
        '',
        (
            'Every number below has an entry in the ledger file next to this'
            ' report, with the files and JSON pointers it was computed from.'
        ),
        '',
    ]

  def _headline_table(
      self, group: tuple[str, str, int, int, int], rows: Sequence[Row]
  ) -> None:
    """Appends the headline table for one configuration group.

    Args:
      group: `(gpu, model, height, width, text_length)` group key.
      rows: Rows belonging to `group`.
    """
    section = _group_title(group)
    self._lines += [f'## {section}', '']
    shown = self._shown(rows)
    hidden = [row for row in rows if row not in shown]
    if not shown:
      self._lines += ['No formal run in this group.', '']
    else:
      headers = [
          'configuration',
          'end to end s/image (median)',
          'min - max',
          'n',
          'denoise s/step (median)',
          'text encode ms',
          'VAE decode ms',
          'speedup vs eager (end to end)',
          'speedup vs eager (denoise step)',
          'init cold s',
          'init warm s',
          'peak VRAM above idle MiB',
          'PSNR vs eager dB (median, min)',
          'SSIM vs eager (median, min)',
          'repeat spread',
          'status',
      ]
      table = [self._headline_row(section, row, shown) for row in shown]
      self._lines += _table(headers, table) + ['']
      if any(row.steady and _others_moved(row.steady) for row in shown):
        self._lines += [
            (
                f'`{OWN_PROCESS}`: other processes on the GPU moved by more'
                ' than 64 MiB during that run'
                f' (`{WARNING_GPU_SHARED_MEMORY_CHANGED}`), so its peak above'
                ' idle is not trustworthy. The figure is the peak memory of'
                " the benchmark's own processes (`/vram/process_peak_mib`); a"
                ' dash means it could not be measured.'
            ),
            '',
        ]
    for row in hidden:
      self._lines.append(
          f'- Not shown: `{row.row_id}` has only informal runs'
          f' ({", ".join(row.latest.result["summary"]["violations"])}).'
      )
    if hidden:
      self._lines.append('')

  def _headline_row(
      self, section: str, row: Row, rows: Sequence[Row]
  ) -> list[str]:
    """Formats one row of a headline table and records its cells in the ledger.

    Args:
      section: Headline section name used in the ledger.
      row: Row to format.
      rows: All shown rows of the group, used to find the eager baseline.

    Returns:
      Formatted cell strings for the headline table.
    """
    steady = row.steady
    ledger = self.ledger
    row_id = row.name
    baseline = self._eager_baseline(row, rows)
    mismatch = self._image_mismatch(row, rows)

    def steady_cell(column: str, pointer: str, formula: str, fmt: str) -> str:
      if steady is None:
        return DASH
      return ledger.cell(
          section, row_id, column, [(steady.path, pointer)], formula, fmt
      )

    def speedup(column: str, pointer: str) -> str:
      if mismatch:
        return NO_SPEEDUP_IMAGE_MISMATCH
      if baseline is None or baseline.steady is None:
        return NO_EAGER
      if steady is None:
        return DASH
      return ledger.cell(
          section,
          row_id,
          column,
          [(baseline.steady.path, pointer), (steady.path, pointer)],
          FORMULA_RATIO,
          'x',
      )

    def init(column: str, cache_state: str) -> str:
      run = row.latest_usable(cache_state)
      if run is None:
        return DASH
      return ledger.cell(
          section,
          row_id,
          column,
          [(run.path, '/init/total_ms')],
          FORMULA_MS_TO_S,
          's',
      )

    if steady is not None and _others_moved(steady):
      # The device-wide peak includes what the other processes took.
      own_peak = steady_cell(
          'peak VRAM of own process MiB',
          '/vram/process_peak_mib',
          FORMULA_IDENTITY,
          'mib',
      )
      peak_vram = f'{own_peak} {OWN_PROCESS}'
    else:
      peak_vram = steady_cell(
          'peak VRAM above idle MiB',
          '/vram/peak_minus_idle_mib',
          FORMULA_IDENTITY,
          'mib',
      )
    minimum = steady_cell(
        'end to end s/image (min)', '/summary/e2e_ms/min', FORMULA_MS_TO_S, 's'
    )
    maximum = steady_cell(
        'end to end s/image (max)', '/summary/e2e_ms/max', FORMULA_MS_TO_S, 's'
    )
    psnr, ssim_text = self._agreement_cells(section, row, rows)
    return [
        row.label,
        steady_cell(
            'end to end s/image (median)',
            '/summary/e2e_ms/median',
            FORMULA_MS_TO_S,
            's',
        ),
        DASH if steady is None else f'{minimum} - {maximum}',
        steady_cell(
            'end to end s/image (n)',
            '/summary/e2e_ms/n',
            FORMULA_IDENTITY,
            'int',
        ),
        steady_cell(
            'denoise s/step (median)',
            '/summary/denoise_step_ms/median',
            FORMULA_MS_TO_S,
            's',
        ),
        steady_cell(
            'text encode ms',
            '/summary/text_encode_ms/median',
            FORMULA_IDENTITY,
            'ms',
        ),
        steady_cell(
            'VAE decode ms',
            '/summary/vae_decode_ms/median',
            FORMULA_IDENTITY,
            'ms',
        ),
        speedup('speedup vs eager (end to end)', '/summary/e2e_ms/median'),
        speedup(
            'speedup vs eager (denoise step)', '/summary/denoise_step_ms/median'
        ),
        init('init cold s', t2i_result.CACHE_COLD),
        init('init warm s', t2i_result.CACHE_WARM),
        peak_vram,
        psnr,
        ssim_text,
        self._spread_cell(section, row),
        STATUS_IMAGE_MISMATCH if mismatch else row.status,
    ]

  def _spread_cell(self, section: str, row: Row) -> str:
    formal_runs = [
        run for run in row.formal_runs if run.e2e_median_ms is not None
    ]
    if not formal_runs:
      return DASH
    if len(formal_runs) < 2:
      return SINGLE_RUN
    return self.ledger.cell(
        section,
        row.name,
        'repeat spread',
        [(run.path, '/summary/e2e_ms/median') for run in formal_runs],
        FORMULA_SPREAD_PCT,
        'pct',
    )

  def _compare_for(
      self, row: Row, rows: Sequence[Row]
  ) -> tuple[str, Mapping[str, Any]] | None:
    """The compare document of a row against an eager row of its group."""
    # Runs are identified by the sha256 of their result file, which the
    # compare document records; a configuration id alone does not tell
    # repeats or GPUs apart.
    eager_sha256: set[str] = set()
    for r in rows:
      if r.is_eager:
        eager_sha256.update(run.sha256 for run in r.runs)
    own_sha256 = {run.sha256 for run in row.runs}
    steady_sha256 = row.steady.sha256 if row.steady else None
    matching = [
        (path, document)
        for path, document in sorted(self._compares.items())
        if document['test']['result_sha256'] in own_sha256
        and document['ref']['result_sha256'] in eager_sha256
    ]
    if not matching:
      return None
    of_steady = [
        item
        for item in matching
        if item[1]['test']['result_sha256'] == steady_sha256
    ]
    return (of_steady or matching)[-1]

  def _image_mismatch(self, row: Row, rows: Sequence[Row]) -> bool:
    """Returns whether a compare file shows a row's images do not match eager.

    Args:
      row: Row to check.
      rows: Rows of the same group, used to locate the eager reference.

    Returns:
      True when a compare file against an eager row in `rows` has a finite
      median SSIM below `IMAGE_MISMATCH_SSIM`; False for an eager row, a row
      without a compare file against an eager row of its group, or a median
      SSIM at or above the limit.
    """
    if row.is_eager:
      return False
    found = self._compare_for(row, rows)
    if found is None:
      return False
    median = found[1]['summary']['ssim']['median']
    return _is_finite_number(median) and median < IMAGE_MISMATCH_SSIM

  def _agreement_cells(
      self, section: str, row: Row, rows: Sequence[Row]
  ) -> tuple[str, str]:
    """Formats PSNR and SSIM agreement cells against the eager row.

    Args:
      section: Section name used in the ledger.
      row: Row to format.
      rows: Rows of the same group, used to locate the eager reference.

    Returns:
      `(psnr_cell, ssim_cell)` formatted strings, or `(DASH, DASH)` if no
      compare file matches.
    """
    found = self._compare_for(row, rows)
    if found is None:
      return DASH, DASH
    path, _ = found
    cells = []
    for name, fmt in (('psnr_db', 'db'), ('ssim', 'ssim')):
      parts = [
          self.ledger.cell(
              section,
              row.name,
              f'{name} vs eager ({statistic})',
              [(path, f'/summary/{name}/{statistic}')],
              FORMULA_IDENTITY,
              fmt,
          )
          for statistic in ('median', 'min')
      ]
      identical = parts == [DASH, DASH]
      cells.append('identical' if identical else ', '.join(parts))
    return cells[0], cells[1]

  def _claim_section(self) -> None:
    """Appends the claim and NVIDIA README reference section."""
    section = 'Claim and reference'
    lines = [
        f'## {section}',
        '',
        f'Claim ({self._claim_source}): {self._claim_text}.',
        '',
        (
            'Measured on this GPU, as the ratio of the eager median to the'
            " row's median (end to end, and per denoising step):"
        ),
        '',
    ]
    any_line = False
    for group, rows in self._groups():
      shown = self._shown(rows)
      for row in shown:
        if row.is_eager or row.steady is None:
          continue
        title = f'{_group_title(group)}: {row.label}'
        if self._image_mismatch(row, shown):
          lines.append(
              f'- {title}: left out, {STATUS_IMAGE_MISMATCH} (median SSIM'
              f' against the eager row below {IMAGE_MISMATCH_SSIM:.2f}; its'
              " images are not the benchmark's images)."
          )
          any_line = True
          continue
        baseline = self._eager_baseline(row, shown)
        if baseline is None or baseline.steady is None:
          lines.append(f'- {title}: {NO_EAGER}.')
          any_line = True
          continue
        unstable = [r.label for r in (row, baseline) if r.unstable]
        if unstable:
          lines.append(
              f'- {title}: left out, {STATUS_UNSTABLE} ({", ".join(unstable)};'
              ' formal runs differ by more than'
              f' {REPEAT_SPREAD_LIMIT_PCT:.0f} %).'
          )
          any_line = True
          continue
        speedups = [
            self.ledger.cell(
                section,
                row.name,
                column,
                [(baseline.steady.path, pointer), (row.steady.path, pointer)],
                FORMULA_RATIO,
                'x',
            )
            for column, pointer in (
                ('speedup vs eager (end to end)', '/summary/e2e_ms/median'),
                (
                    'speedup vs eager (denoise step)',
                    '/summary/denoise_step_ms/median',
                ),
            )
        ]
        single = [r.label for r in (row, baseline) if len(r.formal_runs) < 2]
        note = f' ({SINGLE_RUN}: {", ".join(single)})' if single else ''
        lines.append(
            f'- {title}: {speedups[0]} end to end, {speedups[1]} per'
            f' denoising step over {baseline.label}{note}.'
        )
        any_line = True
    if not any_line:
      lines.append('- No row with a formal run besides eager.')
    lines += [
        '',
        (
            f'Quoted, {TORCH_TENSORRT_README}: "up to 5x compared to eager'
            ' execution".'
        ),
        '',
        (
            'NVIDIA README reference, context only, different GPU'
            f' ({NVIDIA_README}): RTX 5090 (32 GiB), FLUX.2 klein 4B,'
            ' 1024x1024, batch 1, 4 steps, including PIL conversion, excluding'
            ' disk.'
        ),
        '',
    ]
    for label, value, number_format, unit in NVIDIA_FIGURES:
      text = self.ledger.quoted(
          section, 'NVIDIA README', label, value, NVIDIA_README, number_format
      )
      lines.append(f'- {label}: {text} {unit}')
    lines += [
        '',
        (
            "NVIDIA's end-to-end figure includes the conversion to a PIL image."
            ' The same quantity for the PyTorch rows here (end to end plus'
            ' image conversion, median over the timed images):'
        ),
        '',
    ]
    table = []
    for group, rows in self._groups():
      shown = self._shown(rows)
      for row in shown:
        steady = row.steady
        config = row.representative.config
        if (
            steady is None
            or config['backend'] != t2i_result.BACKEND_TORCH
            or self._image_mismatch(row, shown)
        ):
          continue
        table.append([
            _group_title(group),
            row.label,
            self.ledger.cell(
                section,
                row.name,
                'end to end plus image conversion s/image (median)',
                [(steady.path, '/images')],
                FORMULA_SUM_MEDIAN_MS_TO_S,
                's',
                fields=('total_ms', 'postprocess_ms'),
            ),
        ])
    if table:
      lines += _table(
          [
              'group',
              'configuration',
              'end to end plus image conversion s/image (median)',
          ],
          table,
      )
    else:
      lines.append('No PyTorch row with a formal run.')
    self._lines += lines + ['']

  def _hillclimb_baseline(
      self,
      row: Row,
      group: tuple[str, str, int, int, int],
      shown: Sequence[Row],
      groups_by_key: Mapping[tuple[str, str, int, int, int], list[Row]],
  ) -> _HillClimbBaseline | None:
    """Finds the baseline for a results row in the hill-climb section.

    Args:
      row: Row to score.
      group: `(gpu, model, height, width, text_length)` group key of `row`.
      shown: Shown rows in `group`.
      groups_by_key: Mapping from group key to all rows in that group.

    Returns:
      The highest-priority measured or quoted eager baseline, or None if no
      same-group eager row, cross-model measured eager row on the same GPU and
      image size, or matching quoted reference in the hill-climb ledger exists.
    """
    # (1) Same-group eager row.
    eager = self._eager_baseline(row, shown)
    if eager is not None and eager.steady is not None:
      median = eager.steady.e2e_median_ms
      if median is not None:
        return _HillClimbBaseline(
            label=f'{eager.label} (measured)',
            kind='measured',
            cross_model=False,
            source=(eager.steady.path, '/summary/e2e_ms/median'),
            e2e_median_ms=median,
            baseline_row=eager,
            result_sha256=eager.steady.sha256,
        )
    # (2) Cross-model measured eager row on the same GPU and image size.
    gpu, model, height, width, text_length = group
    ref_model = CROSS_MODEL_REFERENCE.get(model)
    if ref_model is not None:
      ref_candidates = [
          (key, groups_by_key[key])
          for key in sorted(groups_by_key)
          if key[0] == gpu
          and key[1] == ref_model
          and key[2] == height
          and key[3] == width
      ]
      ref_candidates.sort(key=lambda item: (item[0][4] != text_length, item[0]))
      for _, ref_rows in ref_candidates:
        ref_shown = self._shown(ref_rows)
        ref_eager = self._eager_baseline(row, ref_shown)
        if ref_eager is not None and ref_eager.steady is not None:
          median = ref_eager.steady.e2e_median_ms
          if median is not None:
            return _HillClimbBaseline(
                label=f'{ref_model} {ref_eager.label} (measured, cross-model)',
                kind='measured',
                cross_model=True,
                source=(ref_eager.steady.path, '/summary/e2e_ms/median'),
                e2e_median_ms=median,
                baseline_row=ref_eager,
                result_sha256=ref_eager.steady.sha256,
            )
    # (3) Same-model quoted reference in --hillclimb_ledger.
    hc = self._hillclimb_ledger
    hc_path = self._hillclimb_ledger_path
    if hc is not None and hc_path is not None:
      env_name = row.representative.config['env_name']
      same_refs = [
          (idx, ref)
          for idx, ref in enumerate(hc['references'])
          if ref['model'] == model
          and ref['backend'] == t2i_result.BACKEND_TORCH
          and ref['mode'] == 'eager'
          and ref['height'] == height
          and ref['width'] == width
          and ref['max_sequence_length'] == text_length
          and ref['gpu'] in (gpu, None)
      ]
      if same_refs:
        same_refs.sort(
            key=lambda item: (
                item[1]['gpu'] != gpu,
                item[1].get('env_name') != env_name,
                item[1]['id'],
            )
        )
        ref_idx, ref = same_refs[0]
        return _HillClimbBaseline(
            label=f'{ref["id"]} (quoted)',
            kind='quoted',
            cross_model=False,
            source=(hc_path, f'/references/{ref_idx}/e2e_median_ms'),
            e2e_median_ms=float(ref['e2e_median_ms']),
            reference_id=ref['id'],
        )
      # (4) Cross-model quoted reference in --hillclimb_ledger.
      if ref_model is not None:
        cross_refs = [
            (idx, ref)
            for idx, ref in enumerate(hc['references'])
            if ref['model'] == ref_model
            and ref['backend'] == t2i_result.BACKEND_TORCH
            and ref['mode'] == 'eager'
            and ref['height'] == height
            and ref['width'] == width
            and ref['gpu'] in (gpu, None)
        ]
        if cross_refs:
          cross_refs.sort(
              key=lambda item: (
                  item[1]['max_sequence_length'] != text_length,
                  item[1]['gpu'] != gpu,
                  item[1]['id'],
              )
          )
          ref_idx, ref = cross_refs[0]
          return _HillClimbBaseline(
              label=f'{ref["id"]} (quoted, cross-model)',
              kind='quoted',
              cross_model=True,
              source=(hc_path, f'/references/{ref_idx}/e2e_median_ms'),
              e2e_median_ms=float(ref['e2e_median_ms']),
              reference_id=ref['id'],
          )
    return None

  def _reference_litert_source(
      self,
      group: tuple[str, str, int, int, int],
      groups_by_key: Mapping[tuple[str, str, int, int, int], list[Row]],
  ) -> tuple[str, str] | None:
    """Finds the fastest scored LiteRT row of the reference model.

    Args:
      group: `(gpu, model, height, width, text_length)` group key.
      groups_by_key: Mapping from group key to all rows in that group.

    Returns:
      `(path, json_pointer)` of the fastest scored LiteRT row for the model's
      cross-model reference in the results or hill-climb ledger, or None if
      the model has no cross-model reference or no scored LiteRT row exists.
    """
    gpu, model, height, width, text_length = group
    ref_model = CROSS_MODEL_REFERENCE.get(model)
    if ref_model is None:
      return None
    ref_groups = [
        (key, groups_by_key[key])
        for key in sorted(groups_by_key)
        if key[0] == gpu
        and key[1] == ref_model
        and key[2] == height
        and key[3] == width
    ]
    ref_groups.sort(key=lambda item: (item[0][4] != text_length, item[0]))
    for ref_key, ref_rows in ref_groups:
      ref_shown = self._shown(ref_rows)
      scored: list[tuple[float, tuple[str, str]]] = []
      for candidate in ref_shown:
        if (
            candidate.is_eager
            or candidate.steady is None
            or candidate.representative.config['backend']
            != t2i_result.BACKEND_LITERT
        ):
          continue
        if candidate.unstable or self._image_mismatch(candidate, ref_shown):
          continue
        median = candidate.steady.e2e_median_ms
        if median is None or median <= 0:
          continue
        ref_base = self._hillclimb_baseline(
            candidate, ref_key, ref_shown, groups_by_key
        )
        if ref_base is None:
          continue
        if (
            ref_base.baseline_row is not None
            and ref_base.baseline_row.unstable
        ):
          continue
        scored.append(
            (median, (candidate.steady.path, '/summary/e2e_ms/median'))
        )
      if scored:
        return min(scored, key=lambda item: item[0])[1]
    hc = self._hillclimb_ledger
    hc_path = self._hillclimb_ledger_path
    if hc is not None and hc_path is not None:
      ledger_drops = [
          (idx, drop)
          for idx, drop in enumerate(hc['drops'])
          if drop['model'] == ref_model
          and drop['backend'] == t2i_result.BACKEND_LITERT
          and drop['gpu'] in (gpu, None)
          and drop['height'] == height
          and drop['width'] == width
      ]
      if ledger_drops:
        exact_gpu = [item for item in ledger_drops if item[1]['gpu'] == gpu]
        pool = exact_gpu or ledger_drops
        max_drop = max(item[1]['drop'] for item in pool)
        latest = [item for item in pool if item[1]['drop'] == max_drop]
        best_idx, _ = min(latest, key=lambda item: item[1]['e2e_median_ms'])
        return (hc_path, f'/drops/{best_idx}/e2e_median_ms')
    return None

  def recorded_drops(self) -> list[dict[str, Any]]:
    """Returns `recorded` drop entries for scored drop rows in the results."""
    hc = self._hillclimb_ledger
    target = hc['target'] if hc is not None else {}
    low = float(target.get('low', TARGET_LOW))
    high = float(target.get('high', TARGET_HIGH))
    groups = self._groups()
    groups_by_key = dict(groups)
    entries: list[dict[str, Any]] = []
    for group, rows in groups:
      shown = self._shown(rows)
      for row in shown:
        if row.is_eager or row.steady is None:
          continue
        drop_num = drop_number(row.representative.config['variant'])
        if drop_num is None:
          continue
        if row.unstable or self._image_mismatch(row, shown):
          continue
        e2e_ms = row.steady.e2e_median_ms
        if e2e_ms is None or e2e_ms <= 0:
          continue
        baseline = self._hillclimb_baseline(row, group, shown, groups_by_key)
        if baseline is None:
          continue
        if (
            baseline.baseline_row is not None
            and baseline.baseline_row.unstable
        ):
          continue
        base_ms = baseline.e2e_median_ms
        speedup = base_ms / e2e_ms
        config = row.steady.config
        entries.append({
            'drop': drop_num,
            'row_id': row.row_id,
            'gpu': row.gpu,
            'model': config['model'],
            'height': config['height'],
            'width': config['width'],
            'max_sequence_length': config['max_sequence_length'],
            'backend': config['backend'],
            'mode': config['mode'],
            'variant': config['variant'],
            'env_name': config['env_name'],
            'e2e_median_ms': e2e_ms,
            'baseline': {
                'kind': baseline.kind,
                'cross_model': baseline.cross_model,
                'reference_id': baseline.reference_id,
                'result_sha256': baseline.result_sha256,
                'e2e_median_ms': base_ms,
            },
            'speedup': speedup,
            'band': ledger_band(speedup, low, high),
            'ms_to_low': max(0.0, e2e_ms - base_ms / low),
            'ms_to_high': max(0.0, e2e_ms - base_ms / high),
            'status': 'single_run' if len(row.formal_runs) < 2 else 'ok',
            'result_sha256': row.steady.sha256,
            'recorded_utc': row.steady.finished,
            'formula': 'recorded',
            'source': None,
            'source_section': None,
            'source_row': None,
            'source_column': None,
        })
    return entries

  def _hillclimb_section(self) -> None:
    """Appends the hill-climb section across all result and ledger groups."""
    self._lines += [
        f'## Hill-climb toward the {TARGET_LOW:g}x to {TARGET_HIGH:g}x target',
        '',
    ]
    groups = self._groups()
    groups_by_key = dict(groups)
    hc = self._hillclimb_ledger
    hc_path = self._hillclimb_ledger_path
    ledger_groups: set[tuple[str, str, int, int, int]] = set()
    if hc is not None:
      for drop in hc['drops']:
        ledger_groups.add((
            drop['gpu'],
            drop['model'],
            drop['height'],
            drop['width'],
            drop['max_sequence_length'],
        ))
    all_groups = sorted(set(groups_by_key) | ledger_groups)
    if not all_groups:
      self._lines += ['No row to score.', '']
    for group in all_groups:
      rows = groups_by_key.get(group, [])
      shown = self._shown(rows)
      items: list[_HillClimbItem] = []
      seen_row_keys: set[tuple[str, str]] = set()
      for row in shown:
        if row.is_eager or row.steady is None:
          continue
        seen_row_keys.add((row.row_id, row.gpu))
        baseline = self._hillclimb_baseline(row, group, shown, groups_by_key)
        items.append(
            _HillClimbItem(
                drop=drop_number(row.representative.config['variant']),
                label=row.label,
                ledger_row=row.name,
                row_source=(row.steady.path, '/summary/e2e_ms/median'),
                e2e_median_ms=row.steady.e2e_median_ms,
                baseline=baseline,
                status=row.status,
                mismatch=self._image_mismatch(row, shown),
                unstable=row.unstable,
            )
        )
      if hc is not None and hc_path is not None:
        for idx, drop in enumerate(hc['drops']):
          drop_group = (
              drop['gpu'],
              drop['model'],
              drop['height'],
              drop['width'],
              drop['max_sequence_length'],
          )
          if drop_group != group:
            continue
          if (drop['row_id'], drop['gpu']) in seen_row_keys:
            continue
          base = drop['baseline']
          tag = (
              f'({base["kind"]}, cross-model)'
              if base['cross_model']
              else f'({base["kind"]})'
          )
          base_name = (
              base['reference_id'] or f'run {base["result_sha256"][:12]}'
          )
          hc_baseline = _HillClimbBaseline(
              label=f'{base_name} {tag}',
              kind=base['kind'],
              cross_model=bool(base['cross_model']),
              source=(hc_path, f'/drops/{idx}/baseline/e2e_median_ms'),
              e2e_median_ms=float(base['e2e_median_ms']),
              reference_id=base['reference_id'],
              result_sha256=base['result_sha256'],
          )
          items.append(
              _HillClimbItem(
                  drop=drop['drop'],
                  label=f'{drop["row_id"]} (ledger)',
                  ledger_row=f'{drop["row_id"]} on {drop["gpu"]} (ledger)',
                  row_source=(hc_path, f'/drops/{idx}/e2e_median_ms'),
                  e2e_median_ms=float(drop['e2e_median_ms']),
                  baseline=hc_baseline,
                  status=drop['status'],
                  mismatch=False,
                  unstable=False,
              )
          )
      self._hillclimb_group_table(group, items, groups_by_key)
    self._lines += [
        (
            f'Bands (`{BAND_BELOW}`, `{BAND_WITHIN}`, `{BAND_ABOVE}`) are'
            ' computed from the unrounded speedup ratios. Rows marked'
            ' `(ledger)` are earlier drops read from the hill-climb ledger.'
            ' Cross-model figures compare speed only (different models,'
            ' different images, no PSNR or SSIM).'
        ),
        '',
    ]

  def _hillclimb_group_table(
      self,
      group: tuple[str, str, int, int, int],
      items: Sequence[_HillClimbItem],
      groups_by_key: Mapping[tuple[str, str, int, int, int], list[Row]],
  ) -> None:
    """Appends the hill-climb table for one group.

    Args:
      group: `(gpu, model, height, width, text_length)` group key.
      items: Result and ledger rows to include in the table.
      groups_by_key: Mapping from group key to all rows in that group.
    """
    section = f'Hill-climb: {_group_title(group)}'
    self._lines += [f'### {section}', '']
    ordered = sorted(
        items,
        key=lambda item: (
            item.drop is None,
            item.drop if item.drop is not None else 0,
            item.label,
        ),
    )
    if not ordered:
      self._lines += ['No row to score.', '']
      return
    table: list[list[str]] = []
    scored_by_drop: dict[int, list[tuple[float, _HillClimbItem]]] = {}
    best_row: tuple[float, str, str, str] | None = None
    ref_litert_cache: tuple[bool, tuple[str, str] | None] = (False, None)
    for item in ordered:
      drop_cell = f'#{item.drop}' if item.drop is not None else DASH
      baseline = item.baseline
      baseline_cell = baseline.label if baseline is not None else DASH
      ms_cell = self.ledger.cell(
          section,
          item.ledger_row,
          'end to end ms (median)',
          [item.row_source],
          FORMULA_IDENTITY,
          'ms',
      )
      unscored_reason: str | None = None
      if item.mismatch:
        unscored_reason = NO_SPEEDUP_IMAGE_MISMATCH
      elif baseline is None:
        unscored_reason = NO_EAGER
      elif item.unstable or (
          baseline.baseline_row is not None and baseline.baseline_row.unstable
      ):
        unscored_reason = NO_SPEEDUP_UNSTABLE
      elif item.e2e_median_ms is None or item.e2e_median_ms <= 0:
        unscored_reason = DASH

      if unscored_reason is not None or baseline is None:
        speedup_cell = unscored_reason or DASH
        band_cell = DASH
        to_low_cell = DASH
        to_high_cell = DASH
        ref_litert_cell = DASH
        change_cell = DASH
      else:
        speedup_cell = self.ledger.cell(
            section,
            item.ledger_row,
            'speedup vs baseline',
            [baseline.source, item.row_source],
            FORMULA_RATIO,
            'x',
        )
        ratio_value = float(self.ledger.entries[-1]['value'])
        band_cell = band(ratio_value)
        to_low_cell = self.ledger.cell(
            section,
            item.ledger_row,
            f'ms to reach {TARGET_LOW:g}x',
            [baseline.source, item.row_source],
            FORMULA_MS_TO_TARGET,
            'ms',
            params={'target': TARGET_LOW},
        )
        to_high_cell = self.ledger.cell(
            section,
            item.ledger_row,
            f'ms to reach {TARGET_HIGH:g}x',
            [baseline.source, item.row_source],
            FORMULA_MS_TO_TARGET,
            'ms',
            params={'target': TARGET_HIGH},
        )
        if baseline.cross_model:
          if not ref_litert_cache[0]:
            ref_litert_cache = (
                True,
                self._reference_litert_source(group, groups_by_key),
            )
          ref_litert = ref_litert_cache[1]
          if ref_litert is not None:
            ref_litert_cell = self.ledger.cell(
                section,
                item.ledger_row,
                'speedup vs reference LiteRT',
                [ref_litert, item.row_source],
                FORMULA_RATIO,
                'x',
            )
          else:
            ref_litert_cell = DASH
        else:
          ref_litert_cell = DASH
        change_cell = DASH
        if item.drop is not None:
          earlier_drops = [d for d in scored_by_drop if d < item.drop]
          if earlier_drops:
            prev_drop = max(earlier_drops)
            prev_item = max(
                scored_by_drop[prev_drop], key=lambda entry: entry[0]
            )[1]
            assert prev_item.baseline is not None
            change_cell = self.ledger.cell(
                section,
                item.ledger_row,
                'change vs previous drop',
                [
                    baseline.source,
                    item.row_source,
                    prev_item.baseline.source,
                    prev_item.row_source,
                ],
                FORMULA_DELTA,
                'signed_x',
            )
          scored_by_drop.setdefault(item.drop, []).append((ratio_value, item))
        if best_row is None or ratio_value > best_row[0]:
          best_row = (ratio_value, item.label, speedup_cell, band_cell)
      table.append([
          drop_cell,
          item.label,
          baseline_cell,
          ms_cell,
          speedup_cell,
          band_cell,
          to_low_cell,
          to_high_cell,
          ref_litert_cell,
          change_cell,
          STATUS_IMAGE_MISMATCH if item.mismatch else item.status,
      ])
    self._lines += _table(
        [
            'drop',
            'configuration',
            'baseline',
            'end to end ms (median)',
            'speedup vs baseline',
            'band',
            f'ms to reach {TARGET_LOW:g}x',
            f'ms to reach {TARGET_HIGH:g}x',
            'speedup vs reference LiteRT',
            'change vs previous drop',
            'status',
        ],
        table,
    )
    self._lines.append('')
    if best_row is not None:
      _, best_label, best_speedup, best_band = best_row
      self._lines.append(
          f'Best scored row: {best_label}, {best_speedup} ({best_band}).'
      )
    else:
      self._lines.append('No row to score.')
    self._lines.append('')

  def _settings_table(
      self, group: tuple[str, str, int, int, int], rows: Sequence[Row]
  ) -> None:
    """Appends the fair-comparison settings table for one group.

    Args:
      group: `(gpu, model, height, width, text_length)` group key.
      rows: Rows belonging to `group`.
    """
    section = f'Fair-comparison settings: {_group_title(group)}'
    self._lines += [f'## {section}', '']
    names: list[tuple[str, str]] = []
    for part in ('precision', 'accelerator'):
      names += [(part, stage) for stage in t2i_result.STAGE_KEYS]
    setting_key_set: set[str] = set()
    for row in rows:
      setting_key_set.update(row.representative.config['settings'])
    setting_keys = sorted(setting_key_set)
    names += [('settings', key) for key in setting_keys]
    table = []
    for part, key in names:
      cells = [f'{part}.{key}']
      for row in rows:
        run = row.representative
        container = run.config[part]
        cells.append(
            self._setting_cell(
                section,
                row,
                f'{part}.{key}',
                run,
                f'/config/{part}/{_escape(key)}',
                key in container,
            )
        )
      table.append(cells)
    for name, pointer in (
        ('max_sequence_length', '/config/max_sequence_length'),
        ('steps', '/config/steps'),
        ('guidance_scale', '/config/guidance_scale'),
    ):
      table.append(
          [name]
          + [
              self._setting_cell(
                  section, row, name, row.representative, pointer, True
              )
              for row in rows
          ]
      )
    table.append(
        ['TensorRT-RTX version']
        + [_tensorrt_version(row.representative.result) for row in rows]
    )
    table.append(
        ['torch version']
        + [
            row.representative.result['software']['packages'].get('torch')
            or NOT_APPLICABLE
            for row in rows
        ]
    )
    self._lines += _table(['setting'] + [row.label for row in rows], table)
    self._lines.append('')

  def _setting_cell(
      self,
      section: str,
      row: Row,
      name: str,
      run: RunRecord,
      pointer: str,
      present: bool,
  ) -> str:
    """A settings cell: never empty; numbers go through the ledger."""
    if not present:
      return NOT_APPLICABLE
    value = resolve_pointer(run.result, pointer)
    if value is None or (isinstance(value, str) and not value):
      return NOT_APPLICABLE
    if isinstance(value, bool):
      return 'on' if value else 'off'
    if isinstance(value, int):
      return self.ledger.cell(
          section,
          row.name,
          name,
          [(run.path, pointer)],
          FORMULA_IDENTITY,
          'int',
      )
    if isinstance(value, float):
      return self.ledger.cell(
          section,
          row.name,
          name,
          [(run.path, pointer)],
          FORMULA_IDENTITY,
          's',
      )
    if isinstance(value, str):
      return _cell_text(value)
    return _cell_text(json.dumps(value, sort_keys=True, allow_nan=False))

  def _software_section(self) -> None:
    """Appends the software and environment reports section."""
    lines = ['## Software', '']
    table = []
    for row in self._rows:
      software = row.representative.result['software']
      packages = ', '.join(
          f'{name} {version}'
          for name, version in sorted(software['packages'].items())
          if version
      )
      libs = '<br>'.join(_cell_text(path) for path in software['loaded_libs'])
      table.append([
          row.gpu,
          f'`{row.row_id}`',
          _cell_text(str(software['python'])),
          packages or NOT_APPLICABLE,
          _tensorrt_version(row.representative.result),
          libs or NOT_APPLICABLE,
          ', '.join(
              f'`{version}`'
              for version in sorted({bench_files_id(run) for run in row.runs})
          )
          or NOT_APPLICABLE,
      ])
    lines += _table(
        [
            'GPU',
            'configuration',
            'python',
            'packages',
            'TensorRT-RTX version',
            'GPU libraries loaded',
            'benchmark files',
        ],
        table,
    )
    lines += [
        '',
        (
            '`benchmark files` identifies the copy of the benchmark that made'
            ' the runs of a row: the first 12 hex digits of the sha256 over'
            ' the names and sha256 of its `.py` files and `prompts.txt`'
            ' (`software.bench_files` of the result);'
            f' `{BENCH_FILES_NOT_RECORDED}` for a result written before that'
            ' was recorded.'
        ),
        '',
    ]
    if self._env_reports:
      lines += ['### Environments', '']
      table = []
      for path, report in sorted(self._env_reports.items()):
        verdict = report.get('verdict') or {}
        failures = verdict.get('failures') or []
        table.append([
            _cell_text(str(report.get('env_name'))),
            _yes_no(verdict.get('eager_usable')),
            _yes_no(verdict.get('trt_usable')),
            _cell_text('; '.join(str(f) for f in failures)) or 'none',
            f'`{path}`',
        ])
      lines += _table(
          [
              'environment',
              'eager usable',
              'trt usable',
              'failed probes',
              'file',
          ],
          table,
      )
      lines.append('')
    self._lines += lines

  def _init_table(self) -> None:
    """Appends the initialization timing breakdown table."""
    section = 'Init'
    table = []
    for row in self._rows:
      for cache_state in _CACHE_ORDER:
        run = row.latest_usable(cache_state)
        if run is None:
          continue
        cells = [row.gpu, f'`{row.row_id}`', cache_state]
        for phase in _INIT_PHASES:
          cells.append(
              self.ledger.cell(
                  section,
                  f'{row.name} ({cache_state})',
                  f'{phase[:-3]} s',
                  [(run.path, f'/init/{phase}')],
                  FORMULA_MS_TO_S,
                  's',
              )
          )
        table.append(cells)
    self._lines += [f'## {section}', '']
    if table:
      self._lines += _table(
          ['GPU', 'configuration', 'cache']
          + [f'{phase[:-3]} s' for phase in _INIT_PHASES],
          table,
      )
    else:
      self._lines.append('No run to show.')
    self._lines.append('')

  def _vram_table(self) -> None:
    """Appends the VRAM usage breakdown table."""
    section = 'VRAM'
    table = []
    for row in self._rows:
      for cache_state in _CACHE_ORDER:
        run = row.latest_usable(cache_state)
        if run is None:
          continue
        cells = [row.gpu, f'`{row.row_id}`', cache_state]
        for column, key in _VRAM_COLUMNS:
          if key in _ABOVE_IDLE_KEYS and _others_moved(run):
            cells.append(NOT_TRUSTWORTHY)
            continue
          cells.append(
              self.ledger.cell(
                  section,
                  f'{row.name} ({cache_state})',
                  column,
                  [(run.path, f'/vram/{key}')],
                  FORMULA_IDENTITY,
                  'mib',
              )
          )
        cells.append(str(run.result['vram']['method']))
        table.append(cells)
    self._lines += [f'## {section}', '']
    if table:
      self._lines += _table(
          ['GPU', 'configuration', 'cache']
          + [column for column, _ in _VRAM_COLUMNS]
          + ['method'],
          table,
      )
      if any(NOT_TRUSTWORTHY in cells for cells in table):
        self._lines += [
            '',
            (
                f'`{NOT_TRUSTWORTHY}`: other processes on the GPU moved by'
                ' more than 64 MiB during that run'
                f' (`{WARNING_GPU_SHARED_MEMORY_CHANGED}`), and the above-idle'
                ' figures are device-wide; they are in the result file.'
            ),
        ]
    else:
      self._lines.append('No run to show.')
    self._lines.append('')

  def _agreement_table(self) -> None:
    """Appends the image agreement summary table."""
    section = 'Image agreement'
    self._lines += [f'## {section}', '']
    if not self._compares:
      self._lines += ['No compare files were given.', '']
      return
    table = []
    for path, document in sorted(self._compares.items()):
      row_name = os.path.basename(path)
      cells = [
          f'`{document["test"]["config_id"]}`',
          f'`{document["ref"]["config_id"]}`',
      ]
      for column, pointer, fmt in (
          ('pairs', '/summary/n', 'int'),
          ('identical pairs', '/summary/n_identical', 'int'),
          ('PSNR dB (median)', '/summary/psnr_db/median', 'db'),
          ('PSNR dB (min)', '/summary/psnr_db/min', 'db'),
          ('SSIM (median)', '/summary/ssim/median', 'ssim'),
          ('SSIM (min)', '/summary/ssim/min', 'ssim'),
      ):
        cells.append(
            self.ledger.cell(
                section,
                row_name,
                column,
                [(path, pointer)],
                FORMULA_IDENTITY,
                fmt,
            )
        )
      sheet = os.path.join(
          os.path.dirname(path), f'sheet__{document["test"]["config_id"]}.png'
      )
      cells.append(f'`{sheet}`' if os.path.isfile(sheet) else NOT_APPLICABLE)
      cells.append(f'`{path}`')
      table.append(cells)
    self._lines += _table(
        [
            'test',
            'reference',
            'pairs',
            'identical pairs',
            'PSNR dB (median)',
            'PSNR dB (min)',
            'SSIM (median)',
            'SSIM (min)',
            'contact sheet',
            'file',
        ],
        table,
    )
    self._lines += [
        '',
        (
            'PSNR is over the pairs that are not identical; a dash means all'
            ' pairs are identical.'
        ),
        '',
    ]

  def _repeats_table(self) -> None:
    """Appends the formal-run repeats table."""
    section = 'Repeats'
    self._lines += [
        f'## {section}',
        '',
        (
            'All formal runs of a configuration, whatever their cache state.'
            ' The spread of their end-to-end medians is the repeat spread of'
            f' the headline tables; above {REPEAT_SPREAD_LIMIT_PCT:.0f} % the'
            f' row is {STATUS_UNSTABLE}.'
        ),
        '',
    ]
    table = []
    for row in self._rows:
      steady = row.steady
      for run in row.formal_runs:
        table.append([
            row.gpu,
            f'`{row.row_id}`',
            run.cache_state,
            run.finished,
            self.ledger.cell(
                section,
                f'{row.name} ({run.path})',
                'end to end s/image (median)',
                [(run.path, '/summary/e2e_ms/median')],
                FORMULA_MS_TO_S,
                's',
            ),
            'numbers of the row' if run is steady else 'repeat',
            f'`{run.path}`',
        ])
    if table:
      self._lines += _table(
          [
              'GPU',
              'configuration',
              'cache',
              'finished',
              'end to end s/image (median)',
              'role',
              'file',
          ],
          table,
      )
    else:
      self._lines.append('No formal run.')
    self._lines.append('')

  def _rejected_section(self) -> None:
    self._lines += ['## Rejected inputs', '']
    if not self._rejected:
      self._lines += ['None.', '']
      return
    for path, findings in self._rejected:
      self._lines.append(f'- `{path}`: {_cell_text(findings)}')
    self._lines.append('')

  def _caveats(self) -> None:
    """Appends the fixed and data-derived caveats section."""
    lines = ['## Caveats', '']
    lines += [f'- {text}' for text in _FIXED_CAVEATS]
    if any(run.config['model'] == 'flux3-image-klein' for run in self._runs):
      lines += [f'- {text}' for text in _FLUX3_CAVEATS]
    lines += ['', '### From the data', '']
    data_lines = []
    for row in self._rows:
      steady = row.steady
      for run in row.runs:
        where = f'`{run.config_id}` (`{run.path}`)'
        if not run.ok:
          error = run.result['error']
          superseded = steady is not None and run.sort_key() < steady.sort_key()
          data_lines.append(
              '- Failed'
              f' run{", superseded by a later successful run" if superseded else ""}:'
              f' {where}: {error["phase"]}:'
              f' {_cell_text(_first_line(error["message"]))}'
          )
        elif not run.formal:
          superseded = steady is not None and run.sort_key() < steady.sort_key()
          data_lines.append(
              '- Informal'
              f' run{", superseded by a later successful run" if superseded else ""}:'
              f' {where}: {", ".join(run.result["summary"]["violations"])}'
          )
        if run.result['warnings']:
          data_lines.append(
              f'- Warnings of {where}:'
              f' {_cell_text(", ".join(run.result["warnings"]))}'
          )
    for group, rows in self._groups():
      shown = self._shown(rows)
      for row in shown:
        if self._image_mismatch(row, shown):
          data_lines.append(
              f'- {_group_title(group)}: `{row.label}` is'
              f' {STATUS_IMAGE_MISMATCH}: its images do not match the eager'
              f" row's (median SSIM below {IMAGE_MISMATCH_SSIM:.2f}; the"
              ' values are in the headline table). Its timings are not'
              " results for the benchmark's images, so it has no speedup and"
              ' is left out of the claim section.'
          )
    copies: dict[str, int] = {}
    for row in self._rows:
      for run in row.runs:
        version = bench_files_id(run)
        copies[version] = copies.get(version, 0) + 1
    if len(copies) > 1:
      data_lines.append(
          '- The runs were made with different copies of the benchmark files: '
          + ', '.join(
              f'`{version}` ({count} run{"s" if count != 1 else ""})'
              for version, count in sorted(copies.items())
          )
          + '. The Software table says which rows.'
      )
    for group, rows in self._groups():
      title = _group_title(group)
      step_counts = sorted(
          {int(row.representative.config['steps']) for row in rows}
      )
      if len(step_counts) > 1:
        data_lines.append(
            f'- {title}: rows use different step counts:'
            f' {", ".join(str(count) for count in step_counts)}; their'
            ' per-image times are not comparable.'
        )
      versions = sorted({
          _tensorrt_version(row.representative.result)
          for row in rows
          if _tensorrt_version(row.representative.result) != NOT_APPLICABLE
      })
      if len(versions) > 1:
        data_lines.append(
            f'- {title}: rows use different TensorRT-RTX versions:'
            f' {", ".join(versions)}.'
        )
      for name in ('prompts', 'latents'):
        hash_set: set[str] = set()
        for row in rows:
          for run in row.usable:
            hash_set.add(str(run.result['inputs'][name]['sha256']))
        hashes = sorted(hash_set)
        if len(hashes) > 1:
          data_lines.append(
              f'- {title}: rows were generated from different {name} files'
              f' (sha256 {", ".join(hashes)}); their images and timings are'
              ' not comparable.'
          )
    lines += data_lines or ['- Nothing to note.']
    self._lines += lines + ['']

  def _sources(self) -> None:
    """Appends the input sources table with file SHA-256 digests."""
    lines = ['## Sources', '']
    table = [[f'`{run.path}`', run.sha256] for run in self._runs]
    for path in sorted(self._compares):
      table.append([f'`{path}`', t2i_protocol.sha256_file(path)])
    for path in sorted(self._env_reports):
      table.append([f'`{path}`', t2i_protocol.sha256_file(path)])
    if self._hillclimb_ledger_path is not None:
      digest = self._hillclimb_ledger_sha256 or t2i_protocol.sha256_file(
          self._hillclimb_ledger_path
      )
      table.append([f'`{self._hillclimb_ledger_path}`', digest])
    if table:
      lines += _table(['file', 'sha256'], sorted(table))
    else:
      lines.append('No input file was usable.')
    self._lines += lines


def generate(
    results: Sequence[str],
    compare: Sequence[str],
    env_reports: Sequence[str],
    out: str,
    ledger: str | None,
    include_informal: bool,
    claim_text: str,
    claim_source: str,
    hillclimb_ledger: str | None = None,
    record_drops: bool = False,
) -> tuple[str, str]:
  """Writes the report and its ledger (and hill-climb ledger if recording).

  Args:
    results: Paths searched for result files.
    compare: Compare files, or directories searched for them.
    env_reports: Environment report files, or directories of them.
    out: The Markdown file to write.
    ledger: The ledger file; None puts it beside the report.
    include_informal: Let informal runs supply numbers.
    claim_text: The claim the measured speedups are set against.
    claim_source: Who made the claim.
    hillclimb_ledger: Optional `t2i-hillclimb-ledger/1` file.
    record_drops: Upsert scored drop rows into `hillclimb_ledger`.

  Returns:
    The paths of the report and of the ledger.

  Raises:
    InputError: If an input path does not exist, a compare file, environment
      report or hill-climb ledger cannot be read or is invalid, or output paths
      collide.
    OSError: If an output cannot be written; no file is replaced then.
  """
  if record_drops and hillclimb_ledger is None:
    raise InputError('--record_drops requires --hillclimb_ledger')
  runs = []
  rejected = []
  for path in find_result_files(results):
    try:
      result = t2i_result.load_result(path)
    except (ValueError, OSError) as e:
      rejected.append((path, str(e)))
      continue
    runs.append(RunRecord(path, t2i_protocol.sha256_file(path), result))
  compares = _load_documents(
      find_json_files(compare, 'compare__'), COMPARE_SCHEMA, _compare_problems
  )
  environments = _load_documents(
      find_json_files(env_reports, 't2i_env'),
      ENV_REPORT_SCHEMA,
      _env_report_problems,
  )
  created_utc = t2i_result.utc_now()
  inputs = {
      'results': list(results),
      'compare': list(compare),
      'env_reports': list(env_reports),
  }
  hc_path: str | None = None
  hc_doc: dict[str, Any] | None = None
  hc_text: str | None = None
  hc_sha256: str | None = None
  if hillclimb_ledger is not None:
    hc_path = os.path.abspath(hillclimb_ledger)
    hc_doc, _ = verify_hillclimb_ledger(hc_path)
    if record_drops:
      probe = Report(
          runs=runs,
          rejected=rejected,
          compares=compares,
          env_reports=environments,
          include_informal=include_informal,
          claim_text=claim_text,
          claim_source=claim_source,
          created_utc=created_utc,
          inputs=inputs,
          hillclimb_ledger_path=hc_path,
          hillclimb_ledger=hc_doc,
      )
      hc_doc = _merge_recorded_drops(hc_doc, probe.recorded_drops())
      verify_hillclimb_ledger_document(hc_doc, hc_path)
      hc_text = serialize_hillclimb_ledger(hc_doc)
      hc_sha256 = hashlib.sha256(hc_text.encode('utf-8')).hexdigest()

  report = Report(
      runs=runs,
      rejected=rejected,
      compares=compares,
      env_reports=environments,
      include_informal=include_informal,
      claim_text=claim_text,
      claim_source=claim_source,
      created_utc=created_utc,
      inputs=inputs,
      hillclimb_ledger_path=hc_path,
      hillclimb_ledger=hc_doc,
      hillclimb_ledger_sha256=hc_sha256,
  )
  text = report.build()
  ledger_path = ledger or default_ledger_path(out)
  if os.path.realpath(ledger_path) == os.path.realpath(out):
    raise InputError(f'{out}: the report and the ledger are the same file')
  if record_drops and hc_path is not None:
    if os.path.realpath(hc_path) in (
        os.path.realpath(out),
        os.path.realpath(ledger_path),
    ):
      raise InputError(
          f'{hc_path}: --hillclimb_ledger must differ from --out and --ledger'
      )
  ledger_text = (
      json.dumps(report.ledger_document(), indent=2, allow_nan=False) + '\n'
  )
  files_to_write = [(out, text), (ledger_path, ledger_text)]
  if record_drops and hc_path is not None and hc_text is not None:
    files_to_write.append((hc_path, hc_text))
  _write_files(files_to_write)
  return out, ledger_path


def default_ledger_path(out: str) -> str:
  """The ledger path used when --ledger is not given."""
  return os.path.splitext(out)[0] + '.json'


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
  """Parses the command line; usage errors exit with status 2."""
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument(
      '--results',
      nargs='+',
      default=None,
      help='Run directories, directories of them, or result.json files.',
  )
  parser.add_argument(
      '--compare',
      nargs='+',
      default=[],
      help='compare__*.json files of compare_images.py, or directories.',
  )
  parser.add_argument(
      '--env_reports',
      nargs='+',
      default=[],
      help='t2i_env.json files of env_report.py, or directories.',
  )
  parser.add_argument('--out', default=None, help='The Markdown report.')
  parser.add_argument(
      '--ledger',
      help='The ledger file (default: the report path with a .json extension).',
  )
  parser.add_argument(
      '--hillclimb_ledger',
      default=None,
      help='Hill-climb ledger file (t2i-hillclimb-ledger/1).',
  )
  parser.add_argument(
      '--record_drops',
      action='store_true',
      help='Upsert scored drop rows into --hillclimb_ledger.',
  )
  parser.add_argument(
      '--verify_ledger',
      default=None,
      help='Verify a t2i-hillclimb-ledger/1 file and exit.',
  )
  parser.add_argument(
      '--source_ledger',
      action='append',
      default=[],
      help='Source t2i-bench-ledger/1 file to check with --verify_ledger.',
  )
  parser.add_argument(
      '--include_informal',
      action='store_true',
      help='Let runs that are not formal supply numbers.',
  )
  parser.add_argument('--claim_text', default=DEFAULT_CLAIM_TEXT)
  parser.add_argument('--claim_source', default=DEFAULT_CLAIM_SOURCE)
  args = parser.parse_args(argv)
  if args.verify_ledger is not None:
    if (
        args.results is not None
        or args.out is not None
        or args.ledger is not None
        or args.compare
        or args.env_reports
        or args.hillclimb_ledger is not None
        or args.record_drops
        or args.include_informal
    ):
      parser.error(
          '--verify_ledger is stand-alone and cannot be combined with report'
          ' options'
      )
    return args
  if args.source_ledger:
    parser.error('--source_ledger requires --verify_ledger')
  if not args.results or not args.out:
    parser.error('--results and --out are required')
  if args.record_drops and not args.hillclimb_ledger:
    parser.error('--record_drops requires --hillclimb_ledger')
  ledger = args.ledger or default_ledger_path(args.out)
  if os.path.realpath(ledger) == os.path.realpath(args.out):
    if args.ledger:
      parser.error('--ledger and --out must be different files')
    parser.error(
        f'--out {args.out} is also the default ledger path (the report path'
        ' with a .json extension); name the report differently or pass'
        ' --ledger'
    )
  if args.record_drops and args.hillclimb_ledger:
    hc_real = os.path.realpath(args.hillclimb_ledger)
    if hc_real in (os.path.realpath(args.out), os.path.realpath(ledger)):
      parser.error('--hillclimb_ledger must differ from --out and --ledger')
  return args


def main(argv: Sequence[str] | None = None) -> int:
  """Command-line entry point; returns the exit status."""
  try:
    args = parse_args(argv)
  except SystemExit as e:
    return e.code if isinstance(e.code, int) else EXIT_USAGE
  if args.verify_ledger is not None:
    try:
      hc_doc, quoted_checked = verify_hillclimb_ledger(
          args.verify_ledger, args.source_ledger
      )
    except (InputError, OSError) as e:
      print(f'report: error: {e}', file=sys.stderr)
      return EXIT_FAILED
    print(
        f'LEDGER_OK {args.verify_ledger}'
        f' references={len(hc_doc["references"])}'
        f' drops={len(hc_doc["drops"])}'
        f' quoted_checked={quoted_checked}'
    )
    return EXIT_OK
  try:
    out, ledger = generate(
        args.results,
        args.compare,
        args.env_reports,
        args.out,
        args.ledger,
        args.include_informal,
        args.claim_text,
        args.claim_source,
        hillclimb_ledger=args.hillclimb_ledger,
        record_drops=args.record_drops,
    )
  except (InputError, OSError) as e:
    print(f'report: error: {e}', file=sys.stderr)
    return EXIT_FAILED
  print(f'REPORT {out}')
  print(f'LEDGER {ledger}')
  return EXIT_OK


def _apply_formula(
    formula: str,
    values: Sequence[Any],
    fields: Sequence[str],
    params: Mapping[str, Any] | None = None,
) -> float | int | None:
  """Computes a ledger value from its source values."""
  if formula == FORMULA_IDENTITY:
    return values[0]
  if formula == FORMULA_MS_TO_S:
    return values[0] / 1000.0
  if formula == FORMULA_RATIO:
    return values[0] / values[1] if values[1] else None
  if formula == FORMULA_SPREAD_PCT:
    return (max(values) / min(values) - 1.0) * 100.0 if min(values) else None
  if formula == FORMULA_SUM_MEDIAN_MS_TO_S:
    sums = []
    for image in values[0]:
      if image['kind'] != 'timed':
        continue
      parts = [image[field] for field in fields]
      if any(part is None for part in parts):
        return None
      sums.append(sum(parts))
    return statistics.median(sums) / 1000.0 if sums else None
  if formula == FORMULA_MS_TO_TARGET:
    target: Any = params.get('target') if params else None
    if not _is_positive_number(target):
      raise InputError(
          f'{FORMULA_MS_TO_TARGET} needs positive params.target, got {target!r}'
      )
    return max(0.0, values[1] - values[0] / float(target))
  if formula == FORMULA_DELTA:
    if len(values) == 2:
      return values[0] - values[1]
    if len(values) == 4:
      if not values[1] or not values[3]:
        return None
      return values[0] / values[1] - values[2] / values[3]
    raise InputError(f'{FORMULA_DELTA} expects 2 or 4 sources')
  raise InputError(f'unknown formula {formula!r}')


def _load_documents(
    paths: Sequence[str],
    schema: str,
    problems_of: Callable[[Mapping[str, Any]], list[str]],
) -> dict[str, Any]:
  """Loads JSON documents of a schema.

  Args:
    paths: The files.
    schema: Value their `schema` key must have.
    problems_of: Returns what a document lacks of the things the report reads
      from it; empty if nothing.

  Returns:
    The documents by path.

  Raises:
    InputError: If a file cannot be read, has another schema or lacks
      something.
  """
  documents = {}
  for path in paths:
    try:
      with open(path, encoding='utf-8') as f:
        document = _loads_strict_json(f.read())
    except (OSError, ValueError) as e:
      raise InputError(f'{path}: cannot read: {e}') from e
    if not isinstance(document, dict) or document.get('schema') != schema:
      raise InputError(f'{path}: not a {schema} file')
    problems = problems_of(document)
    if problems:
      raise InputError(
          f'{path}: not a usable {schema} file: {"; ".join(problems)}'
      )
    documents[path] = document
  return documents


def _compare_problems(document: Mapping[str, Any]) -> list[str]:
  """What a compare document lacks of the things the report reads."""
  problems = []
  for side in ('ref', 'test'):
    record = document.get(side)
    if not isinstance(record, dict):
      problems.append(f'`{side}` is not an object')
      continue
    for key in ('config_id', 'result_sha256'):
      if not isinstance(record.get(key), str):
        problems.append(f'`{side}.{key}` is not a string')
  summary = document.get('summary')
  if not isinstance(summary, dict):
    return problems + ['`summary` is not an object']
  for key in ('n', 'n_identical'):
    value = summary.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
      problems.append(f'`summary.{key}` is not a count')
  for key in ('psnr_db', 'ssim'):
    statistics_ = summary.get(key)
    if not isinstance(statistics_, dict):
      problems.append(f'`summary.{key}` is not an object')
      continue
    for statistic in ('median', 'min'):
      value = statistics_.get(statistic)
      if value is not None and not _is_finite_number(value):
        problems.append(
            f'`summary.{key}.{statistic}` is neither a number nor null'
        )
  return problems


def _env_report_problems(document: Mapping[str, Any]) -> list[str]:
  """What an environment report lacks of the things the report reads."""
  problems = []
  if not isinstance(document.get('env_name'), str):
    problems.append('`env_name` is not a string')
  verdict = document.get('verdict')
  if not isinstance(verdict, dict):
    return problems + ['`verdict` is not an object']
  for key in ('eager_usable', 'trt_usable'):
    value = verdict.get(key)
    if value is not None and not isinstance(value, bool):
      problems.append(f'`verdict.{key}` is not true, false or null')
  failures = verdict.get('failures')
  if not isinstance(failures, list) or not all(
      isinstance(failure, str) for failure in failures
  ):
    problems.append('`verdict.failures` is not a list of strings')
  return problems


def bench_files_id(run: RunRecord) -> str:
  """Identifies the copy of the benchmark files that made a run.

  Args:
    run: The run.

  Returns:
    The first 12 hex digits of the sha256 over the sorted names and sha256
    values in `software.bench_files`, or 'not recorded' for a result that
    has no such record.
  """
  files = run.result['software'].get('bench_files')
  if not files:
    return BENCH_FILES_NOT_RECORDED
  text = json.dumps(sorted(files.items()), separators=(',', ':'))
  return hashlib.sha256(text.encode('utf-8')).hexdigest()[:12]


def _is_finite_number(value: Any) -> bool:
  return (
      isinstance(value, (int, float))
      and not isinstance(value, bool)
      and math.isfinite(value)
  )


def _is_positive_number(value: Any) -> bool:
  return _is_finite_number(value) and float(value) > 0.0


def _is_non_negative_number(value: Any) -> bool:
  return _is_finite_number(value) and float(value) >= 0.0


def _is_positive_int(value: Any) -> bool:
  return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _is_non_empty_str(value: Any) -> bool:
  return isinstance(value, str) and bool(value)


def _is_sha256(value: Any) -> bool:
  return isinstance(value, str) and bool(_SHA256_RE.fullmatch(value))


def _drop_sort_key(
    drop: Mapping[str, Any],
) -> tuple[str, int, int, int, int, str, str]:
  return (
      str(drop['model']),
      int(drop['height']),
      int(drop['width']),
      int(drop['max_sequence_length']),
      int(drop['drop']),
      str(drop['row_id']),
      str(drop['gpu']),
  )


def _find_forbidden_path(value: Any, location: str) -> str | None:
  """Returns a finding if any string contains '/tmp/' or starts with '/'."""
  if isinstance(value, str):
    if '/tmp/' in value or value.startswith('/'):
      return f'{location}: forbidden path value {value!r}'
    return None
  if isinstance(value, dict):
    for key in sorted(value):
      next_loc = f'{location}.{key}' if location else str(key)
      found = _find_forbidden_path(value[key], next_loc)
      if found is not None:
        return found
    return None
  if isinstance(value, list):
    for idx, item in enumerate(value):
      label = ''
      if isinstance(item, dict):
        tag = item.get('id') or item.get('row_id')
        if isinstance(tag, str) and tag:
          label = f'({tag})'
      found = _find_forbidden_path(item, f'{location}[{idx}]{label}')
      if found is not None:
        return found
  return None


def _merge_recorded_drops(
    ledger: Mapping[str, Any], recorded: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
  """Upserts recorded drops into a copy of a hill-climb ledger."""
  by_key: dict[tuple[str, str], dict[str, Any]] = {}
  for existing in ledger['drops']:
    by_key[(existing['row_id'], existing['gpu'])] = dict(existing)
  for entry in recorded:
    key = (entry['row_id'], entry['gpu'])
    existing = by_key.get(key)
    if existing is not None and existing['formula'] == FORMULA_QUOTED:
      continue
    by_key[key] = dict(entry)
  merged_drops = sorted(by_key.values(), key=_drop_sort_key)
  return {
      'schema': ledger['schema'],
      'target': dict(ledger['target']),
      'sources': [dict(src) for src in ledger['sources']],
      'references': [dict(ref) for ref in ledger['references']],
      'drops': merged_drops,
  }


def _others_moved(run: RunRecord) -> bool:
  """Whether other processes changed the GPU memory during a run."""
  return WARNING_GPU_SHARED_MEMORY_CHANGED in run.result['warnings']


def _write_files(files: Sequence[tuple[str, str]]) -> None:
  """Writes several text files, all of them or none.

  Every file is written under a temporary name first and renamed only when
  all have been written, so that a failure leaves the previous files as they
  were.

  Args:
    files: `(path, text)` of each file.

  Raises:
    OSError: If a directory cannot be created or a file cannot be written.
  """
  temporary_paths = []
  try:
    for path, text in files:
      if os.path.isdir(path):
        raise IsADirectoryError(f'{path} is a directory')
      os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
      temporary_path = f'{path}.tmp{os.getpid()}'
      temporary_paths.append(temporary_path)
      with open(temporary_path, 'w', encoding='utf-8') as f:
        f.write(text)
    for temporary_path, (path, _) in zip(temporary_paths, files):
      os.replace(temporary_path, path)
  finally:
    for temporary_path in temporary_paths:
      if os.path.exists(temporary_path):
        os.remove(temporary_path)


def _tensorrt_version(result: Mapping[str, Any]) -> str:
  """TensorRT-RTX version a run used, as far as the result knows."""
  software = result['software']
  runner = software.get('runner') or {}
  reported = runner.get('tensorrt_rtx') or {}
  if reported.get('runtime_version'):
    return str(reported['runtime_version'])
  if result['config']['accelerator']['transformer'] == 'pytorch-eager':
    return NOT_APPLICABLE
  for name in _TENSORRT_PACKAGES:
    version = software['packages'].get(name)
    if version:
      return f'{version} ({name})'
  return NOT_APPLICABLE


def _group_title(group: tuple[str, str, int, int, int]) -> str:
  gpu, model, height, width, text_length = group
  return f'{gpu}, {model}, {height}x{width}, text length {text_length}'


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
  """Returns the lines of a Markdown table."""
  lines = [
      '| ' + ' | '.join(headers) + ' |',
      '|' + '|'.join(' --- ' for _ in headers) + '|',
  ]
  lines += [
      '| ' + ' | '.join(_table_cell(cell) for cell in row) + ' |'
      for row in rows
  ]
  return lines


def _table_cell(text: str) -> str:
  """Escapes a cell value so nothing in it ends the Markdown cell or row.

  Applied to every cell, whatever it was built from; a pipe that is already
  escaped is left alone.

  Args:
    text: Raw cell text.

  Returns:
    Cell text with unescaped pipes escaped and newlines replaced by spaces.
  """
  return _UNESCAPED_PIPE.sub(r'\\|', text).replace('\n', ' ')


def _cell_text(text: str) -> str:
  """Makes text safe inside a Markdown table cell."""
  return text.replace('|', '\\|').replace('\n', ' ')


def _code_list(paths: Sequence[str]) -> str:
  return ', '.join(f'`{path}`' for path in paths) if paths else 'none'


def _escape(token: str) -> str:
  """Escapes a key for use in a JSON pointer."""
  return token.replace('~', '~0').replace('/', '~1')


def _first_line(text: str) -> str:
  lines = text.splitlines()
  return lines[0] if lines else ''


def _yes_no(value: Any) -> str:
  if value is None:
    return 'unknown'
  return 'yes' if value else 'no'


if __name__ == '__main__':
  sys.exit(main())
