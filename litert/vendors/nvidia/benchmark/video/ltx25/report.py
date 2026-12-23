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
"""Markdown report and number ledger of the LTX-2.5 benchmark.

  report.py --results PATH [PATH]... [--compare PATH]...
            --out report.md [--ledger report.json]
            [--include_informal] [--claim_text TEXT] [--claim_source TEXT]

Reads every result.json below the --results paths (run directories written by
bench_ltx25_torch.py and bench_ltx25_litert.py; `attempts/` directories are
skipped) and the compare__*.json files of compare_videos.py, and writes one
Markdown report alongside a machine-verifiable number ledger.

A row of the report is a configuration on one GPU (`config_id` without its
trailing cache state). Cold and warm runs of a configuration are joined: the
steady-state numbers come from the latest usable warm run (else the latest
usable run), and the init times come from each cache state. All formal runs of
a configuration are repeats of each other; if their end-to-end medians differ
by more than 3 % the row is marked UNSTABLE and kept out of the claim section.
Informal runs stay out of headline tables unless --include_informal is given.
A result file that does not validate is listed under Rejected inputs, never
dropped.

Peak VRAM above idle is a device-wide figure. For a run carrying the warning
GPU_SHARED_MEMORY_CHANGED (other processes on the GPU moved by more than 64
MiB while it ran) that figure is not trustworthy, so the headline table prints
the peak of the benchmark's own processes marked `(own process)`, and the VRAM
table prints `not trustworthy` in place of the above-idle figures of that run.

Every number printed in the report is first recorded in the ledger (--ledger,
default: the report path with a .json extension) with the file and JSON
pointer of each value it was computed from and the name of the formula.
Formulas:

  identity       the source value
  ms_to_s        source / 1000
  sum_ms_to_s    sum(sources) / 1000
  ratio          first source / second source
  spread_pct     (max / min - 1) * 100 over the sources
  per_second     first source / (second source / 1000)
  rtf            (frames / fps) / (ms / 1000)
  ms_to_target   max(0, second source - first source / params.target)
  quoted         a figure quoted from the named document, not measured

Standard library only.

Exit status: 0 success, 2 usage, 3 an input cannot be read or is not what its
schema says, or an output cannot be written (report and ledger are written
together or not at all).
"""

import argparse
from collections.abc import Callable, Iterable, Mapping, Sequence
import dataclasses
import hashlib
import json
import math
import os
import re
import sys
from typing import Any

from litert.vendors.nvidia.benchmark.video.ltx25 import protocol
from litert.vendors.nvidia.benchmark.video.ltx25 import result as result_mod
from litert.vendors.nvidia.benchmark.video.ltx25 import run as run_mod

LEDGER_SCHEMA = 't2v-bench-ledger/1'
COMPARE_SCHEMA = 't2v-bench-compare/1'
EXIT_OK = 0
EXIT_USAGE = 2
EXIT_FAILED = 3

DEFAULT_CLAIM_TEXT = 'the 2x to 3x speedup target over PyTorch eager'
DEFAULT_CLAIM_SOURCE = 'benchmark target'

REPEAT_SPREAD_LIMIT_PCT = 3.0
TARGET_LOW = 2.0
TARGET_HIGH = 3.0
BAND_BELOW = 'below 2x'
BAND_WITHIN = '2x to 3x'
BAND_ABOVE = 'above 3x'

NO_EAGER = 'n/a (no eager row)'
SINGLE_RUN = 'single run'
STATUS_UNSTABLE = 'UNSTABLE'
VIDEO_MISMATCH_SSIM = protocol.MISMATCH_SSIM
STATUS_VIDEO_MISMATCH = 'VIDEO MISMATCH'
NO_SPEEDUP_VIDEO_MISMATCH = 'n/a (video mismatch)'
NOT_COMPARABLE = 'n/a (not comparable)'
STATUS_FAILED = 'FAILED'
DASH = '-'
UNKNOWN_GPU = 'unknown GPU'
NOT_APPLICABLE = 'n/a'
BENCH_FILES_NOT_RECORDED = 'not recorded'
OWN_PROCESS = '(own process)'
NOT_TRUSTWORTHY = 'not trustworthy'
WARNING_GPU_SHARED_MEMORY_CHANGED = run_mod.WARNING_GPU_SHARED_MEMORY_CHANGED

FORMULA_IDENTITY = 'identity'
FORMULA_MS_TO_S = 'ms_to_s'
FORMULA_SUM_MS_TO_S = 'sum_ms_to_s'
FORMULA_RATIO = 'ratio'
FORMULA_SPREAD_PCT = 'spread_pct'
FORMULA_PER_SECOND = 'per_second'
FORMULA_RTF = 'rtf'
FORMULA_MS_TO_TARGET = 'ms_to_target'
FORMULA_QUOTED = 'quoted'

_FORMULA_DESCRIPTIONS = {
    FORMULA_IDENTITY: 'the source value',
    FORMULA_MS_TO_S: 'source / 1000',
    FORMULA_SUM_MS_TO_S: 'sum(sources) / 1000',
    FORMULA_RATIO: 'first source / second source',
    FORMULA_SPREAD_PCT: '(max / min - 1) * 100 over the sources',
    FORMULA_PER_SECOND: 'first source / (second source / 1000)',
    FORMULA_RTF: '(frames / fps) / (ms / 1000)',
    FORMULA_MS_TO_TARGET: (
        'max(0, second source - first source / params.target)'
    ),
    FORMULA_QUOTED: 'a figure quoted from the named document, not measured',
}

_TENSORRT_PACKAGES = ('tensorrt-rtx', 'tensorrt-rtx-cu12', 'tensorrt-rtx-cu13')
_INIT_PHASES = result_mod.INIT_KEYS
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
_ABOVE_IDLE_KEYS = (
    'peak_minus_idle_mib',
    'peak_init_minus_idle_mib',
    'peak_generate_minus_idle_mib',
)
_UNESCAPED_PIPE = re.compile(r'(?<!\\)\|')
_CACHE_ORDER = (
    result_mod.CACHE_COLD,
    result_mod.CACHE_WARM,
    result_mod.CACHE_NONE,
)
_FORMATS = {
    's': '{:.3f}',
    's2': '{:.2f}',
    'ms': '{:.1f}',
    'mib': '{:.0f}',
    'x': '{:.2f}x',
    'db': '{:.2f}',
    'ssim': '{:.4f}',
    'pct': '{:.1f} %',
    'int': '{:d}',
}

_HEADLINE_HEADERS = (
    'configuration',
    'end to end s/clip (median)',
    'min - max',
    'n',
    'exec s/clip',
    'model load + unload s/clip',
    'text encode s',
    'denoise s/step',
    'denoise s',
    'video decode s',
    'audio decode s',
    'real-time factor',
    'speedup vs eager (end to end)',
    'speedup vs eager (exec)',
    'speedup vs eager (denoise step)',
    'init cold s',
    'init warm s',
    'peak VRAM above idle MiB',
    'video PSNR dB, SSIM vs eager',
    'audio log-mel MAE dB, SNR dB vs eager',
    'parity',
    'repeat spread',
    'status',
)

_FIXED_CAVEATS = (
    (
        'Lifecycle and 24 GB baseline (L9, section 3): upstream LTX-2.5 builds'
        ' and disposes each pipeline block inside every clip (Gemma text'
        ' encoder, transformer, video VAE, audio VAE and vocoder). Because the'
        ' bf16 transformer (~42 GB) and bf16 text encoder (~26 GB) do not fit'
        ' together on a 24 GB GPU, the formal 24 GB PyTorch baseline'
        ' (`eager_fp8`) uses upstream `--quantization fp8-cast` for the'
        ' transformer with `--text_encoder_offload cpu` (fallback'
        ' `eager_stream` streams both; 48 GB+ GPUs may run resident bf16'
        ' `eager`). Both backends load and free models inside a clip, so'
        ' `total_ms` includes model load and unload time on both sides;'
        ' execution-only (`exec s/clip`) and `model load + unload s/clip` are'
        ' reported separately.'
    ),
    (
        'PyTorch deviations from upstream `DistilledPipeline` (E1 to E6): E1'
        ' block attributes are wrapped in timing proxies; E2 under `--noise'
        ' canonical`, `GaussianNoiser` and `euler_ancestral_denoising_loop` are'
        ' patched during each clip to feed canonical float32 init and step'
        ' noise while leaving upstream sampler math untouched (restored in a'
        ' `finally`); E3 the formal `one_stage` pipeline is composed from'
        ' upstream stage-1 functions (8 distilled steps at target size followed'
        ' directly by decode, omitting the spatial upsampler and stage 2); E4'
        ' text-encoder offload mode is set separately from the transformer; E5'
        ' `gpu_model` and `streaming_model` contexts are wrapped to separate'
        ' load, execution and unload time per block; E6 clips are written as'
        ' 8-bit RGB PNG frames and PCM16 WAV audio outside the timed region'
        ' without MP4 muxing.'
    ),
    (
        'End-to-end time is measured with the GPU synchronised at every stage'
        ' border and excludes 8-bit video / PCM16 audio conversion'
        ' (`postprocess_ms`) and disk writes (`write_ms`). Statistics are over'
        ' the timed clips only; warm-up clips are excluded.'
    ),
    (
        'Noise contracts: frame-by-frame and audio parity between backends is'
        ' only meaningful under the `canonical` noise contract (shared float32'
        ' init and ancestral step noise files). Pairs using `upstream` (device'
        ' RNG) or `canonical+vae-rng` are marked `comparable: false` and'
        f' reported as `{NOT_COMPARABLE}` in quality and parity cells, and are'
        f' never flagged `{STATUS_VIDEO_MISMATCH}`.'
    ),
    (
        'Video VAE: both backends use the deterministic convolutional bf16'
        ' video VAE so decoded frames are comparable under canonical noise. A'
        ' diffusion video VAE draws its own decode noise, producing the'
        ' `canonical+vae-rng` contract.'
    ),
    (
        'Whether a row generated matching clips is checked only where a'
        ' comparable compare file against the eager row is given'
        ' (`compare_videos.py`). A comparable row whose median SSIM against'
        f' eager is below {VIDEO_MISMATCH_SSIM:.2f} is marked'
        f' {STATUS_VIDEO_MISMATCH}: its timings are not results for matching'
        ' clips, so speedups read'
        f' `{NO_SPEEDUP_VIDEO_MISMATCH}` and it is left out of the claim'
        ' section. A dash in the quality and parity columns means the clips of'
        ' that row were not checked.'
    ),
    (
        'Environment constraints (L11): upstream `ltx-pipelines` depends on'
        ' `torch`, `torchaudio`, `torchvision`, `transformers>=5.8.0,<5.15`,'
        ' `safetensors`, `accelerate`, `einops`, `numpy`, `scipy>=1.14`,'
        ' `colour-science`, `av`, `pillow`, `openimageio`, `cloudpickle` and'
        ' `tqdm`. The optional `natten` extra is only needed for the diffusion'
        ' video VAE and is not required with the convolutional video VAE.'
    ),
    (
        'Peak VRAM above idle is the highest device-wide `memory.used` reported'
        ' by `nvidia-smi` during the run minus the idle median before loading.'
        ' On a shared GPU it includes what other processes allocate meanwhile;'
        ' the VRAM table therefore also reports the benchmark process peak and'
        ' the range of other processes. Init times depend on the operating'
        ' system page cache, which the benchmark does not reset.'
    ),
)


class Error(Exception):
  """The report cannot be produced from the given inputs."""


def target_band(ratio: float) -> str:
  """Classifies an unrounded speedup ratio against the 2x to 3x target band."""
  if ratio < TARGET_LOW:
    return BAND_BELOW
  if ratio <= TARGET_HIGH:
    return BAND_WITHIN
  return BAND_ABOVE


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
    return result_mod.cache_owner(self.config_id)

  @property
  def gpu(self) -> str:
    """Name of the GPU the run used."""
    return self.result['gpu']['name'] or UNKNOWN_GPU

  @property
  def ok(self) -> bool:
    """Whether the run succeeded."""
    return self.result['status'] == result_mod.STATUS_OK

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
    """Median end-to-end time of the timed clips, or None without any."""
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
    warm = [r for r in usable if r.cache_state == result_mod.CACHE_WARM]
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
    """Short name of the row inside the table of its profile."""
    config = self.representative.config
    name = f'{config["backend"]} {config["mode"]}'
    if config['variant']:
      name += f' {config["variant"]}'
    return f'{name} [{config["env_name"]}]'

  @property
  def is_eager(self) -> bool:
    """Whether this is a PyTorch eager row (`mode` starts with `'eager'`)."""
    config = self.representative.config
    return config['backend'] == result_mod.BACKEND_TORCH and str(
        config['mode']
    ).startswith('eager')

  @property
  def spread_pct(self) -> float | None:
    """Spread of the formal runs' medians in percent; None below 2 runs."""
    medians = [
        median
        for run in self.formal_runs
        if (median := run.e2e_median_ms) is not None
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


class Ledger:
  """Records every number of the report with its sources and formula."""

  def __init__(self, documents: Mapping[str, Any]):
    """Initializes the instance.

    Args:
      documents: The parsed JSON documents numbers may come from, by path.
    """
    self._documents = documents
    self.entries: list[dict[str, Any]] = []

  def cell_and_value(
      self,
      section: str,
      row: str,
      column: str,
      sources: Sequence[tuple[str, str]],
      formula: str,
      number_format: str,
      params: Mapping[str, Any] | None = None,
  ) -> tuple[str, float | int | None]:
    """Computes a number, records it, and returns `(text, unrounded_value)`.

    Args:
      section: Report section name recorded in the ledger entry.
      row: Row identifier recorded in the ledger entry.
      column: Column name recorded in the ledger entry.
      sources: Sequence of `(document_path, json_pointer)` pairs to resolve.
      formula: Formula identifier passed to `_apply_formula`.
      number_format: Format key in `_FORMATS` used to render the text cell.
      params: Optional formula parameters. None passes no extra parameters.

    Returns:
      A `(text, value)` tuple, or `(DASH, None)` when any source resolves to
      None or `_apply_formula` returns None.
    """
    values = [
        resolve_pointer(self._documents[path], pointer)
        for path, pointer in sources
    ]
    if any(value is None for value in values):
      return DASH, None
    value = _apply_formula(formula, values, params)
    if value is None:
      return DASH, None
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
    if params:
      entry['params'] = dict(params)
    self.entries.append(entry)
    return text, value

  def cell(
      self,
      section: str,
      row: str,
      column: str,
      sources: Sequence[tuple[str, str]],
      formula: str,
      number_format: str,
      params: Mapping[str, Any] | None = None,
  ) -> str:
    """Computes a number, records it, and returns its formatted text.

    Args:
      section: Section of the report the number is printed in.
      row: Row the number belongs to.
      column: Column or name of the number.
      sources: `(path, JSON pointer)` of each value the number comes from.
      formula: Name of the formula (see the module docstring).
      number_format: Key of the number format.
      params: Optional formula parameters (for example `{'target': 2.0}`).

    Returns:
      The formatted number, or '-' if a source value is null (nothing is
      recorded then).
    """
    text, _ = self.cell_and_value(
        section, row, column, sources, formula, number_format, params
    )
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
    Error: If the pointer does not exist in the document.
  """
  value = document
  if not pointer:
    return value
  for token in pointer.split('/')[1:]:
    token = token.replace('~1', '/').replace('~0', '~')
    try:
      value = value[int(token)] if isinstance(value, list) else value[token]
    except (KeyError, IndexError, ValueError, TypeError) as e:
      raise Error(f'pointer {pointer!r} does not exist') from e
  return value


def find_result_files(paths: Iterable[str]) -> list[str]:
  """Finds the `result.json` files below paths, skipping `attempts/`.

  Args:
    paths: Run directories, directories of them, or result files.

  Returns:
    The absolute paths, sorted.

  Raises:
    Error: If a path does not exist.
  """
  found: set[str] = set()
  for path in paths:
    if os.path.isfile(path):
      found.add(os.path.abspath(path))
      continue
    if not os.path.isdir(path):
      raise Error(f'{path}: no such file or directory')
    for root, directory_names, file_names in os.walk(path):
      directory_names[:] = sorted(
          name for name in directory_names if name != result_mod.ATTEMPTS_DIR
      )
      if result_mod.RESULT_NAME in file_names:
        found.add(
            os.path.abspath(os.path.join(root, result_mod.RESULT_NAME))
        )
  return sorted(found)


def find_json_files(paths: Iterable[str], prefix: str) -> list[str]:
  """Finds JSON files given directly or by name prefix below directories.

  Args:
    paths: Files, or directories searched recursively.
    prefix: Name prefix of the files wanted inside directories.

  Returns:
    The absolute paths, sorted.

  Raises:
    Error: If a path does not exist.
  """
  found: set[str] = set()
  for path in paths:
    if os.path.isfile(path):
      found.add(os.path.abspath(path))
      continue
    if not os.path.isdir(path):
      raise Error(f'{path}: no such file or directory')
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
      include_informal: bool,
      claim_text: str,
      claim_source: str,
      created_utc: str,
      inputs: Mapping[str, Sequence[str]],
  ):
    """Initializes the instance.

    Args:
      runs: The valid results.
      rejected: `(path, findings)` of result files that did not validate.
      compares: Compare documents by path.
      include_informal: Let informal runs supply numbers.
      claim_text: The claim the measured speedups are set against.
      claim_source: Who made the claim.
      created_utc: Generation time.
      inputs: The command-line paths, by option name.
    """
    self._runs = sorted(runs, key=RunRecord.sort_key)
    self._rejected = rejected
    self._compares = compares
    self._include_informal = include_informal
    self._claim_text = claim_text
    self._claim_source = claim_source
    self._created_utc = created_utc
    self._inputs = inputs
    documents: dict[str, Any] = {run.path: run.result for run in self._runs}
    documents.update(compares)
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
    """Returns the ledger as a `t2v-bench-ledger/1` document."""
    return {
        'schema': LEDGER_SCHEMA,
        'created_utc': self._created_utc,
        'formulas': dict(_FORMULA_DESCRIPTIONS),
        'entries': self.ledger.entries,
    }

  # Grouping and baseline selection.

  def _group_key(self, row: Row) -> tuple[str, str, str]:
    config = row.representative.config
    return (row.gpu, str(config['model']), str(config['profile']))

  def _groups(self) -> list[tuple[tuple[str, str, str], list[Row]]]:
    groups: dict[tuple[str, str, str], list[Row]] = {}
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
    """Selects the PyTorch eager baseline for `row` in its group.

    Among usable torch rows whose mode starts with `'eager'`, prefers:
    (1) matching `env_name`, (2) no variant, (3) smallest end-to-end median.

    Args:
      row: Row whose baseline is being selected.
      rows: All rows in the same hardware/model/profile group.

    Returns:
      The preferred eager baseline `Row`, or None if no usable eager row exists
      in `rows`.
    """
    candidates = [
        candidate
        for candidate in rows
        if candidate.is_eager and candidate.steady is not None
    ]
    if not candidates:
      return None
    env_name = row.representative.config['env_name']
    same_env = [
        candidate
        for candidate in candidates
        if candidate.representative.config['env_name'] == env_name
    ]
    pool = same_env or candidates
    plain = [
        candidate
        for candidate in pool
        if not candidate.representative.config['variant']
    ]
    pool = plain or pool

    def _median_key(candidate: Row) -> tuple[float, str]:
      steady = candidate.steady
      median = None if steady is None else steady.e2e_median_ms
      return (float('inf') if median is None else median, candidate.row_id)

    return min(pool, key=_median_key)

  # Sections.

  def _header(self) -> None:
    formal = sum(1 for run in self._runs if run.formal)
    informal = sum(1 for run in self._runs if run.ok and not run.formal)
    failed = sum(1 for run in self._runs if not run.ok)
    self._lines += [
        '# LTX-2.5 text-to-video + audio benchmark report',
        '',
        f'Generated: {self._created_utc}',
        '',
        f'- Results: {_code_list(self._inputs["results"])}',
        f'- Compare files: {_code_list(self._inputs["compare"])}',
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
      self, group: tuple[str, str, str], rows: Sequence[Row]
  ) -> None:
    """Appends the headline speedup and timing table for one group."""
    section = _group_title(group)
    self._lines += [f'## {section}', '']
    shown = self._shown(rows)
    hidden = [row for row in rows if row not in shown]
    if not shown:
      self._lines += ['No formal run in this group.', '']
    else:
      table = [self._headline_row(section, row, shown) for row in shown]
      self._lines += _table(_HEADLINE_HEADERS, table) + ['']
      self._lines += [self._baseline_note(shown), '']
      self._lines += [
          (
              '`real-time factor` = clip duration in seconds (`frames / fps`)'
              ' divided by end-to-end median seconds per clip.'
          ),
          '',
      ]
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

  def _baseline_note(self, shown: Sequence[Row]) -> str:
    """Describes which eager row(s) served as baseline for a headline table."""
    by_baseline: dict[str, list[str]] = {}
    labels_by_id: dict[str, str] = {}
    for row in shown:
      baseline = self._eager_baseline(row, shown)
      if baseline is None:
        continue
      labels_by_id[baseline.row_id] = baseline.label
      by_baseline.setdefault(baseline.row_id, []).append(row.label)
    if not by_baseline:
      return 'Baseline: none (no usable PyTorch eager row in this group).'
    if len(by_baseline) == 1:
      baseline_id = next(iter(by_baseline))
      return f'Baseline: `{labels_by_id[baseline_id]}` (`{baseline_id}`).'
    parts = [
        f'`{labels_by_id[bid]}` (for {", ".join(f"`{u}`" for u in users)})'
        for bid, users in by_baseline.items()
    ]
    return (
        'Baselines (same environment preferred, then no variant, then smallest'
        f' end-to-end median): {"; ".join(parts)}.'
    )

  def _headline_row(
      self, section: str, row: Row, rows: Sequence[Row]
  ) -> list[str]:
    """Builds the formatted Markdown table cells for one headline row."""
    steady = row.steady
    ledger = self.ledger
    row_id = row.name
    baseline = self._eager_baseline(row, rows)
    mismatch = self._video_mismatch(row, rows)

    def steady_cell(column: str, pointer: str, formula: str, fmt: str) -> str:
      if steady is None:
        return DASH
      return ledger.cell(
          section, row_id, column, [(steady.path, pointer)], formula, fmt
      )

    def steady_stat(
        column: str, stat_key: str, field: str, formula: str, fmt: str
    ) -> str:
      if steady is None or not isinstance(
          steady.result['summary'].get(stat_key), dict
      ):
        return DASH
      return ledger.cell(
          section,
          row_id,
          column,
          [(steady.path, f'/summary/{stat_key}/{field}')],
          formula,
          fmt,
      )

    def load_unload_cell() -> str:
      if steady is None:
        return DASH
      summary = steady.result['summary']
      if not isinstance(summary.get('load_ms'), dict) or not isinstance(
          summary.get('unload_ms'), dict
      ):
        return DASH
      return ledger.cell(
          section,
          row_id,
          'model load + unload s/clip',
          [
              (steady.path, '/summary/load_ms/median'),
              (steady.path, '/summary/unload_ms/median'),
          ],
          FORMULA_SUM_MS_TO_S,
          's',
      )

    def rtf_cell() -> str:
      if steady is None or not isinstance(
          steady.result['summary'].get('e2e_ms'), dict
      ):
        return DASH
      return ledger.cell(
          section,
          row_id,
          'real-time factor',
          [
              (steady.path, '/config/frames'),
              (steady.path, '/config/fps'),
              (steady.path, '/summary/e2e_ms/median'),
          ],
          FORMULA_RTF,
          's',
      )

    def speedup(column: str, stat_key: str) -> str:
      if steady is None:
        return DASH
      if mismatch:
        return NO_SPEEDUP_VIDEO_MISMATCH
      baseline_steady = None if baseline is None else baseline.steady
      if baseline_steady is None:
        return NO_EAGER
      if not isinstance(
          baseline_steady.result['summary'].get(stat_key), dict
      ) or not isinstance(steady.result['summary'].get(stat_key), dict):
        return DASH
      pointer = f'/summary/{stat_key}/median'
      return ledger.cell(
          section,
          row_id,
          column,
          [(baseline_steady.path, pointer), (steady.path, pointer)],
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
    minimum = steady_stat(
        'end to end s/clip (min)', 'e2e_ms', 'min', FORMULA_MS_TO_S, 's'
    )
    maximum = steady_stat(
        'end to end s/clip (max)', 'e2e_ms', 'max', FORMULA_MS_TO_S, 's'
    )
    min_max = (
        DASH
        if (minimum == DASH and maximum == DASH)
        else f'{minimum} - {maximum}'
    )
    video_qual, audio_qual, parity_text = self._agreement_cells(
        section, row, rows
    )
    return [
        row.label,
        steady_stat(
            'end to end s/clip (median)',
            'e2e_ms',
            'median',
            FORMULA_MS_TO_S,
            's',
        ),
        min_max,
        steady_stat(
            'end to end s/clip (n)', 'e2e_ms', 'n', FORMULA_IDENTITY, 'int'
        ),
        steady_stat('exec s/clip', 'exec_ms', 'median', FORMULA_MS_TO_S, 's'),
        load_unload_cell(),
        steady_stat(
            'text encode s', 'text_encode_ms', 'median', FORMULA_MS_TO_S, 's'
        ),
        steady_stat(
            'denoise s/step', 'denoise_step_ms', 'median', FORMULA_MS_TO_S, 's'
        ),
        steady_stat('denoise s', 'denoise_ms', 'median', FORMULA_MS_TO_S, 's'),
        steady_stat(
            'video decode s',
            'video_vae_decode_ms',
            'median',
            FORMULA_MS_TO_S,
            's',
        ),
        steady_stat(
            'audio decode s',
            'audio_vae_decode_ms',
            'median',
            FORMULA_MS_TO_S,
            's',
        ),
        rtf_cell(),
        speedup('speedup vs eager (end to end)', 'e2e_ms'),
        speedup('speedup vs eager (exec)', 'exec_ms'),
        speedup('speedup vs eager (denoise step)', 'denoise_step_ms'),
        init('init cold s', result_mod.CACHE_COLD),
        init('init warm s', result_mod.CACHE_WARM),
        peak_vram,
        video_qual,
        audio_qual,
        parity_text,
        self._spread_cell(section, row),
        STATUS_VIDEO_MISMATCH if mismatch else row.status,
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
    eager_sha256: set[str] = set()
    for candidate in rows:
      if candidate.is_eager:
        for run in candidate.runs:
          eager_sha256.add(run.sha256)
    own_sha256 = {run.sha256 for run in row.runs}
    steady_sha256 = row.steady.sha256 if row.steady else None
    matching = [
        (path, document)
        for path, document in sorted(self._compares.items())
        if document['test']['result_sha256'] in own_sha256
        and document['reference']['result_sha256'] in eager_sha256
    ]
    if not matching:
      return None
    baseline = self._eager_baseline(row, rows)
    if baseline is not None:
      baseline_sha256 = {run.sha256 for run in baseline.runs}
      of_baseline = [
          item
          for item in matching
          if item[1]['reference']['result_sha256'] in baseline_sha256
      ]
      if of_baseline:
        matching = of_baseline
    of_steady = [
        item
        for item in matching
        if item[1]['test']['result_sha256'] == steady_sha256
    ]
    if of_steady:
      matching = of_steady
    baseline_steady = None if baseline is None else baseline.steady
    if baseline_steady is not None:
      of_baseline_steady = [
          item
          for item in matching
          if item[1]['reference']['result_sha256'] == baseline_steady.sha256
      ]
      if of_baseline_steady:
        matching = of_baseline_steady
    return matching[-1]

  def _video_mismatch(self, row: Row, rows: Sequence[Row]) -> bool:
    """Whether a comparable compare file shows a row's clips fail parity.

    False for an eager row, for a row without a compare file against an eager
    row of its group, for any compare file with `comparable == False`, and for
    a median SSIM at or above `VIDEO_MISMATCH_SSIM` (unless `parity_level` is
    explicitly `'mismatch'`).

    Args:
      row: Row to check for video mismatch.
      rows: All rows in the same hardware/model/profile group.

    Returns:
      True if the row's compare file indicates a video mismatch.
    """
    if row.is_eager:
      return False
    found = self._compare_for(row, rows)
    if found is None:
      return False
    document = found[1]
    if not _is_comparable(document):
      return False
    summary = document['summary']
    ssim_median = summary['ssim']['median']
    if _is_finite_number(ssim_median) and ssim_median < VIDEO_MISMATCH_SSIM:
      return True
    return summary.get('parity_level') == protocol.PARITY_MISMATCH

  def _agreement_cells(
      self, section: str, row: Row, rows: Sequence[Row]
  ) -> tuple[str, str, str]:
    """Returns `(video quality, audio quality, parity)` for a headline row."""
    found = self._compare_for(row, rows)
    if found is None:
      return DASH, DASH, DASH
    path, document = found
    if not _is_comparable(document):
      return NOT_COMPARABLE, NOT_COMPARABLE, NOT_COMPARABLE
    summary = document['summary']

    psnr = self.ledger.cell(
        section,
        row.name,
        'video PSNR dB vs eager (median)',
        [(path, '/summary/psnr_db/median')],
        FORMULA_IDENTITY,
        'db',
    )
    if psnr == DASH and _frames_identical(summary):
      psnr = 'identical'
    ssim_text = self.ledger.cell(
        section,
        row.name,
        'video SSIM vs eager (median)',
        [(path, '/summary/ssim/median')],
        FORMULA_IDENTITY,
        'ssim',
    )
    video_cell = (
        DASH if (psnr == DASH and ssim_text == DASH) else f'{psnr}, {ssim_text}'
    )

    audio = summary.get('audio')
    if isinstance(audio, Mapping):
      mae = self.ledger.cell(
          section,
          row.name,
          'audio log-mel MAE dB vs eager (median)',
          [(path, '/summary/audio/log_mel_mae_db/median')],
          FORMULA_IDENTITY,
          'db',
      )
      snr = self.ledger.cell(
          section,
          row.name,
          'audio SNR dB vs eager (median)',
          [(path, '/summary/audio/snr_db/median')],
          FORMULA_IDENTITY,
          'db',
      )
      if snr == DASH and _audio_identical(summary, audio):
        snr = 'identical'
      audio_cell = (
          DASH if (mae == DASH and snr == DASH) else f'{mae}, {snr}'
      )
    else:
      audio_cell = DASH

    parity_cell = _parity_text(summary)
    return video_cell, audio_cell, parity_cell

  def _claim_section(self) -> None:
    """Appends the claim and target-band summary section."""
    section = 'Claim and target band'
    lines = [
        f'## {section}',
        '',
        f'Claim ({self._claim_source}): {self._claim_text}.',
        '',
        (
            f'Target band: `{BAND_WITHIN}` (`{BAND_BELOW}` if unrounded ratio'
            f' < {TARGET_LOW:.1f}, `{BAND_WITHIN}` if {TARGET_LOW:.1f} <= ratio'
            f' <= {TARGET_HIGH:.1f}, `{BAND_ABOVE}` if ratio >'
            f' {TARGET_HIGH:.1f}).'
        ),
        '',
        (
            'Measured on this GPU as the ratio of the eager median to the'
            " row's median (end to end with target band and ms to reach 2x,"
            ' exec, and per denoising step):'
        ),
        '',
    ]
    any_line = False
    for group, rows in self._groups():
      shown = self._shown(rows)
      for row in shown:
        row_steady = row.steady
        if row.is_eager or row_steady is None:
          continue
        title = f'{_group_title(group)}: {row.label}'
        if self._video_mismatch(row, shown):
          lines.append(
              f'- {title}: left out, {STATUS_VIDEO_MISMATCH} (median SSIM'
              f' against the eager row below {VIDEO_MISMATCH_SSIM:.2f}; its'
              " clips do not match the benchmark's clips)."
          )
          any_line = True
          continue
        baseline = self._eager_baseline(row, shown)
        baseline_steady = None if baseline is None else baseline.steady
        if baseline is None or baseline_steady is None:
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
        e2e_sources = [
            (baseline_steady.path, '/summary/e2e_ms/median'),
            (row_steady.path, '/summary/e2e_ms/median'),
        ]
        e2e_text, e2e_ratio = self.ledger.cell_and_value(
            section,
            row.name,
            'speedup vs eager (end to end)',
            e2e_sources,
            FORMULA_RATIO,
            'x',
        )
        band = (
            target_band(float(e2e_ratio))
            if e2e_ratio is not None
            else NOT_APPLICABLE
        )
        ms_to_2x = self.ledger.cell(
            section,
            row.name,
            'ms to reach 2x',
            e2e_sources,
            FORMULA_MS_TO_TARGET,
            'ms',
            params={'target': TARGET_LOW},
        )
        if isinstance(
            baseline_steady.result['summary'].get('exec_ms'), dict
        ) and isinstance(row_steady.result['summary'].get('exec_ms'), dict):
          exec_text = self.ledger.cell(
              section,
              row.name,
              'speedup vs eager (exec)',
              [
                  (baseline_steady.path, '/summary/exec_ms/median'),
                  (row_steady.path, '/summary/exec_ms/median'),
              ],
              FORMULA_RATIO,
              'x',
          )
        else:
          exec_text = DASH
        if isinstance(
            baseline_steady.result['summary'].get('denoise_step_ms'), dict
        ) and isinstance(
            row_steady.result['summary'].get('denoise_step_ms'), dict
        ):
          step_text = self.ledger.cell(
              section,
              row.name,
              'speedup vs eager (denoise step)',
              [
                  (baseline_steady.path, '/summary/denoise_step_ms/median'),
                  (row_steady.path, '/summary/denoise_step_ms/median'),
              ],
              FORMULA_RATIO,
              'x',
          )
        else:
          step_text = DASH
        single = [
            entry.label
            for entry in (row, baseline)
            if len(entry.formal_runs) < 2
        ]
        note = f' ({SINGLE_RUN}: {", ".join(single)})' if single else ''
        lines.append(
            f'- {title}: {e2e_text} end to end ({band}; ms to reach 2x:'
            f' {ms_to_2x} ms), {exec_text} exec, {step_text} per denoising'
            f' step over {baseline.label}{note}.'
        )
        any_line = True
    if not any_line:
      lines.append('- No row with a formal run besides eager.')
    self._lines += lines + ['']

  def _settings_table(
      self, group: tuple[str, str, str], rows: Sequence[Row]
  ) -> None:
    """Appends the fair-comparison settings table for one group."""
    section = f'Fair-comparison settings: {_group_title(group)}'
    self._lines += [f'## {section}', '']
    names: list[tuple[str, str]] = []
    for part in ('precision', 'accelerator'):
      names += [(part, stage) for stage in result_mod.STAGE_KEYS]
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
        ('pipeline', '/config/pipeline'),
        ('steps', '/config/steps'),
        ('frames', '/config/frames'),
        ('fps', '/config/fps'),
        ('noise_contract', '/config/noise_contract'),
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
        ['deviations']
        + [
            ', '.join(row.representative.config['deviations']) or 'none'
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
    return _cell_text(json.dumps(value, sort_keys=True))

  def _software_section(self) -> None:
    """Appends the software versions table."""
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
            f' `{BENCH_FILES_NOT_RECORDED}` for a result without that record.'
        ),
        '',
    ]
    self._lines += lines

  def _init_table(self) -> None:
    """Appends the initialization-time breakdown table."""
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
    """Appends the video and audio parity agreement table."""
    section = 'Video and audio agreement'
    self._lines += [f'## {section}', '']
    if not self._compares:
      self._lines += ['No compare files were given.', '']
      return
    table = []
    for path, document in sorted(self._compares.items()):
      row_name = os.path.basename(path)
      comparable = _is_comparable(document)
      reason = _incomparable_reason(document)
      comp_cell = (
          'yes'
          if comparable
          else (f'no ({_cell_text(reason)})' if reason else 'no')
      )
      summary = document['summary']
      cells = [
          f'`{document["test"]["config_id"]}`',
          f'`{document["reference"]["config_id"]}`',
          comp_cell,
          self.ledger.cell(
              section,
              row_name,
              'clips',
              [(path, '/summary/n_clips')],
              FORMULA_IDENTITY,
              'int',
          ),
          self.ledger.cell(
              section,
              row_name,
              'frames',
              [(path, '/summary/n_frames')],
              FORMULA_IDENTITY,
              'int',
          ),
          self.ledger.cell(
              section,
              row_name,
              'identical frames',
              [(path, '/summary/n_identical_frames')],
              FORMULA_IDENTITY,
              'int',
          ),
      ]
      if not comparable:
        cells.extend([NOT_COMPARABLE] * 8)
      else:
        psnr_parts = [
            self.ledger.cell(
                section,
                row_name,
                f'PSNR dB ({stat})',
                [(path, f'/summary/psnr_db/{stat}')],
                FORMULA_IDENTITY,
                'db',
            )
            for stat in ('median', 'min')
        ]
        if psnr_parts == [DASH, DASH]:
          psnr_cell = 'identical' if _frames_identical(summary) else DASH
        else:
          psnr_cell = ', '.join(psnr_parts)
        ssim_parts = [
            self.ledger.cell(
                section,
                row_name,
                f'SSIM ({stat})',
                [(path, f'/summary/ssim/{stat}')],
                FORMULA_IDENTITY,
                'ssim',
            )
            for stat in ('median', 'min')
        ]
        ssim_cell = (
            DASH if ssim_parts == [DASH, DASH] else ', '.join(ssim_parts)
        )
        if isinstance(summary.get('temporal_ssim'), Mapping):
          t_ssim_cell = self.ledger.cell(
              section,
              row_name,
              'temporal SSIM (median)',
              [(path, '/summary/temporal_ssim/median')],
              FORMULA_IDENTITY,
              'ssim',
          )
        else:
          t_ssim_cell = DASH
        if isinstance(summary.get('flicker_ratio'), Mapping):
          flicker_cell = self.ledger.cell(
              section,
              row_name,
              'flicker ratio (median)',
              [(path, '/summary/flicker_ratio/median')],
              FORMULA_IDENTITY,
              's',
          )
        else:
          flicker_cell = DASH
        audio = summary.get('audio')
        if isinstance(audio, Mapping):
          mae_parts = [
              self.ledger.cell(
                  section,
                  row_name,
                  f'audio log-mel MAE dB ({stat})',
                  [(path, f'/summary/audio/log_mel_mae_db/{stat}')],
                  FORMULA_IDENTITY,
                  'db',
              )
              for stat in ('median', 'max')
          ]
          mae_cell = DASH if mae_parts == [DASH, DASH] else ', '.join(mae_parts)
          snr_parts = [
              self.ledger.cell(
                  section,
                  row_name,
                  f'audio SNR dB ({stat})',
                  [(path, f'/summary/audio/snr_db/{stat}')],
                  FORMULA_IDENTITY,
                  'db',
              )
              for stat in ('median', 'min')
          ]
          if snr_parts == [DASH, DASH]:
            snr_cell = 'identical' if _audio_identical(summary, audio) else DASH
          else:
            snr_cell = ', '.join(snr_parts)
          pearson_parts = [
              self.ledger.cell(
                  section,
                  row_name,
                  f'audio Pearson r ({stat})',
                  [(path, f'/summary/audio/pearson_r/{stat}')],
                  FORMULA_IDENTITY,
                  'ssim',
              )
              for stat in ('median', 'min')
          ]
          pearson_cell = (
              DASH
              if pearson_parts == [DASH, DASH]
              else ', '.join(pearson_parts)
          )
        else:
          mae_cell = DASH
          snr_cell = DASH
          pearson_cell = DASH
        cells.extend([
            psnr_cell,
            ssim_cell,
            t_ssim_cell,
            flicker_cell,
            mae_cell,
            snr_cell,
            pearson_cell,
            _parity_text(summary),
        ])
      cells.append(f'`{path}`')
      table.append(cells)
    self._lines += _table(
        [
            'test',
            'reference',
            'comparable',
            'clips',
            'frames',
            'identical frames',
            'PSNR dB (median, min)',
            'SSIM (median, min)',
            'temporal SSIM (median)',
            'flicker ratio (median)',
            'audio log-mel MAE dB (median, max)',
            'audio SNR dB (median, min)',
            'audio Pearson r (median, min)',
            'parity',
            'file',
        ],
        table,
    )
    self._lines += [
        '',
        (
            'PSNR is over the frames that are not identical; SNR is over'
            ' non-identical, non-silent audio clips; `identical` means every'
            ' compared frame or clip matched bit-for-bit.'
        ),
        '',
    ]

  def _repeats_table(self) -> None:
    """Appends the per-configuration repeat runs table."""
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
                'end to end s/clip (median)',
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
              'end to end s/clip (median)',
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
    """Appends fixed and data-derived caveats to the report."""
    lines = ['## Caveats', '']
    lines += [f'- {text}' for text in _FIXED_CAVEATS]
    lines += ['', '### From the data', '']
    data_lines: list[str] = []
    for row in self._rows:
      steady = row.steady
      for run in row.runs:
        where = f'`{run.config_id}` (`{run.path}`)'
        if not run.ok:
          error = run.result['error']
          superseded = steady is not None and run.sort_key() < steady.sort_key()
          suffix = (
              ', superseded by a later successful run' if superseded else ''
          )
          data_lines.append(
              f'- Failed run{suffix}: {where}: {error["phase"]}:'
              f' {_cell_text(_first_line(error["message"]))}'
          )
        elif not run.formal:
          superseded = steady is not None and run.sort_key() < steady.sort_key()
          suffix = (
              ', superseded by a later successful run' if superseded else ''
          )
          data_lines.append(
              f'- Informal run{suffix}: {where}:'
              f' {", ".join(run.result["summary"]["violations"])}'
          )
        if run.result['warnings']:
          data_lines.append(
              f'- Warnings of {where}:'
              f' {_cell_text(", ".join(run.result["warnings"]))}'
          )
    for group, rows in self._groups():
      shown = self._shown(rows)
      for row in shown:
        if self._video_mismatch(row, shown):
          data_lines.append(
              f'- {_group_title(group)}: `{row.label}` is'
              f' {STATUS_VIDEO_MISMATCH}: its clips do not match the eager'
              f" row's (median SSIM below {VIDEO_MISMATCH_SSIM:.2f}; the"
              ' values are in the headline table). Its timings are not'
              " results for the benchmark's clips, so it has no speedup and"
              ' is left out of the claim section.'
          )
    for path, document in sorted(self._compares.items()):
      if not _is_comparable(document):
        reason = _incomparable_reason(document) or 'not comparable'
        data_lines.append(
            f'- Compare `{document["test"]["config_id"]}` vs'
            f' `{document["reference"]["config_id"]}` (`{path}`) is not'
            f' comparable ({_cell_text(reason)}); quality and parity cells'
            f' read `{NOT_COMPARABLE}`.'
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
      pipelines = sorted(
          {str(row.representative.config['pipeline']) for row in rows}
      )
      if len(pipelines) > 1:
        data_lines.append(
            f'- {title}: rows use different pipelines:'
            f' {", ".join(pipelines)}; their per-clip times are not'
            ' directly comparable.'
        )
      step_counts = sorted(
          {int(row.representative.config['steps']) for row in rows}
      )
      if len(step_counts) > 1:
        data_lines.append(
            f'- {title}: rows use different step counts:'
            f' {", ".join(str(count) for count in step_counts)}; their'
            ' per-clip times are not comparable.'
        )
      contracts = sorted(
          {str(row.representative.config['noise_contract']) for row in rows}
      )
      if len(contracts) > 1:
        data_lines.append(
            f'- {title}: rows use different noise contracts:'
            f' {", ".join(contracts)}.'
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
      content_id_set: set[str] = set()
      for row in rows:
        for run in row.usable:
          if run.result['inputs'].get('content_id'):
            content_id_set.add(str(run.result['inputs']['content_id']))
      content_ids = sorted(content_id_set)
      if len(content_ids) > 1:
        data_lines.append(
            f'- {title}: rows were generated from different inputs'
            f' (content_id {", ".join(content_ids)}); their clips and timings'
            ' are not comparable.'
        )
      prompt_hash_set: set[str] = set()
      for row in rows:
        for run in row.usable:
          prompts = run.result['inputs'].get('prompts')
          if isinstance(prompts, Mapping) and prompts.get('sha256'):
            prompt_hash_set.add(str(prompts['sha256']))
      prompt_hashes = sorted(prompt_hash_set)
      if len(prompt_hashes) > 1:
        data_lines.append(
            f'- {title}: rows were generated from different prompts files'
            f' (sha256 {", ".join(prompt_hashes)}); their clips and timings'
            ' are not comparable.'
        )
    lines += data_lines or ['- Nothing to note.']
    self._lines += lines + ['']

  def _sources(self) -> None:
    lines = ['## Sources', '']
    table = [[f'`{run.path}`', run.sha256] for run in self._runs]
    for path in sorted(self._compares):
      table.append([f'`{path}`', protocol.sha256_file(path)])
    if table:
      lines += _table(['file', 'sha256'], sorted(table))
    else:
      lines.append('No input file was usable.')
    self._lines += lines


def generate(
    results: Sequence[str],
    compare: Sequence[str],
    out: str,
    ledger: str | None = None,
    include_informal: bool = False,
    claim_text: str = DEFAULT_CLAIM_TEXT,
    claim_source: str = DEFAULT_CLAIM_SOURCE,
) -> tuple[str, str]:
  """Writes the report and its ledger atomically (both or neither).

  Args:
    results: Paths searched for result files.
    compare: Compare files, or directories searched for them.
    out: The Markdown file to write.
    ledger: The ledger file; None puts it beside the report.
    include_informal: Let informal runs supply numbers.
    claim_text: The claim the measured speedups are set against.
    claim_source: Who made the claim.

  Returns:
    The paths of the report and of the ledger.

  Raises:
    Error: If an input path does not exist, a compare file cannot be read
      or lacks what the report reads from it, or the two output paths are the
      same file.
    OSError: If an output cannot be written; neither file is replaced then.
  """
  runs: list[RunRecord] = []
  rejected: list[tuple[str, str]] = []
  for path in find_result_files(results):
    try:
      result = result_mod.load_result(path)
    except (ValueError, OSError) as e:
      rejected.append((path, str(e)))
      continue
    runs.append(RunRecord(path, protocol.sha256_file(path), result))
  compares = _load_documents(
      find_json_files(compare, 'compare__'), COMPARE_SCHEMA, _compare_problems
  )
  report_builder = Report(
      runs=runs,
      rejected=rejected,
      compares=compares,
      include_informal=include_informal,
      claim_text=claim_text,
      claim_source=claim_source,
      created_utc=result_mod.utc_now(),
      inputs={
          'results': list(results),
          'compare': list(compare),
      },
  )
  text = report_builder.build()
  ledger_path = ledger or default_ledger_path(out)
  if os.path.realpath(ledger_path) == os.path.realpath(out):
    raise Error(f'{out}: the report and the ledger are the same file')
  ledger_text = (
      json.dumps(report_builder.ledger_document(), indent=2, allow_nan=False)
      + '\n'
  )
  _write_files([(out, text), (ledger_path, ledger_text)])
  return out, ledger_path


def default_ledger_path(out: str) -> str:
  """The ledger path used when --ledger is not given."""
  return os.path.splitext(out)[0] + '.json'


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
  """Parses the command line; usage errors exit with status 2.

  Args:
    argv: Command-line arguments without the program name. None parses
      `sys.argv[1:]`.

  Returns:
    The parsed CLI arguments.
  """
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument(
      '--results',
      nargs='+',
      required=True,
      help='Run directories, directories of them, or result.json files.',
  )
  parser.add_argument(
      '--compare',
      nargs='+',
      default=[],
      help='compare__*.json files of compare_videos.py, or directories.',
  )
  parser.add_argument('--out', required=True, help='The Markdown report.')
  parser.add_argument(
      '--ledger',
      help='The ledger file (default: the report path with a .json extension).',
  )
  parser.add_argument(
      '--include_informal',
      action='store_true',
      help='Let runs that are not formal supply numbers.',
  )
  parser.add_argument('--claim_text', default=DEFAULT_CLAIM_TEXT)
  parser.add_argument('--claim_source', default=DEFAULT_CLAIM_SOURCE)
  args = parser.parse_args(argv)
  ledger = args.ledger or default_ledger_path(args.out)
  if os.path.realpath(ledger) == os.path.realpath(args.out):
    if args.ledger:
      parser.error('--ledger and --out must be different files')
    parser.error(
        f'--out {args.out} is also the default ledger path (the report path'
        ' with a .json extension); name the report differently or pass'
        ' --ledger'
    )
  return args


def main(argv: Sequence[str] | None = None) -> int:
  """Command-line entry point; returns the exit status."""
  try:
    args = parse_args(argv)
  except SystemExit as e:
    return e.code if isinstance(e.code, int) else EXIT_USAGE
  try:
    out, ledger = generate(
        args.results,
        args.compare,
        args.out,
        args.ledger,
        args.include_informal,
        args.claim_text,
        args.claim_source,
    )
  except (Error, OSError) as e:
    print(f'report: error: {e}', file=sys.stderr)
    return EXIT_FAILED
  print(f'REPORT {out}')
  print(f'LEDGER {ledger}')
  return EXIT_OK


def _apply_formula(
    formula: str,
    values: Sequence[Any],
    params: Mapping[str, Any] | None = None,
) -> float | int | None:
  """Computes a ledger value from its source values.

  Args:
    formula: Formula identifier (one of the `FORMULA_*` constants).
    values: Resolved numeric source values for the formula.
    params: Optional extra parameters (e.g. `{'target': ...}` for
      `FORMULA_MS_TO_TARGET`). None passes no parameters.

  Returns:
    The computed value, or None when a required denominator is zero (ratio,
    per-second, RTF, or spread percentage with a zero minimum).

  Raises:
    Error: If `formula` is unknown or `ms_to_target` has an invalid target.
  """
  if formula == FORMULA_IDENTITY:
    return values[0]
  if formula == FORMULA_MS_TO_S:
    return values[0] / 1000.0
  if formula == FORMULA_SUM_MS_TO_S:
    return sum(values) / 1000.0
  if formula == FORMULA_RATIO:
    return values[0] / values[1] if values[1] else None
  if formula == FORMULA_SPREAD_PCT:
    return (max(values) / min(values) - 1.0) * 100.0 if min(values) else None
  if formula == FORMULA_PER_SECOND:
    return values[0] / (values[1] / 1000.0) if values[1] else None
  if formula == FORMULA_RTF:
    if not values[1] or not values[2]:
      return None
    return (values[0] / values[1]) / (values[2] / 1000.0)
  if formula == FORMULA_MS_TO_TARGET:
    target = None if params is None else params.get('target')
    if target is None or not _is_finite_number(target) or float(target) <= 0:
      raise Error(
          f'ms_to_target requires a positive target, got {target!r}'
      )
    return max(0.0, values[1] - values[0] / float(target))
  raise Error(f'unknown formula {formula!r}')


def _load_documents(
    paths: Sequence[str],
    schema: str,
    problems_of: Callable[[Mapping[str, Any]], list[str]],
) -> dict[str, Any]:
  """Loads JSON documents of a schema and checks required fields."""
  documents: dict[str, Any] = {}
  for path in paths:
    try:
      with open(path, encoding='utf-8') as f:
        document = protocol.loads_strict_json(f.read())
    except (OSError, ValueError) as e:
      raise Error(f'{path}: cannot read: {e}') from e
    if not isinstance(document, dict) or document.get('schema') != schema:
      raise Error(f'{path}: not a {schema} file')
    problems = problems_of(document)
    if problems:
      raise Error(
          f'{path}: not a usable {schema} file: {"; ".join(problems)}'
      )
    documents[path] = document
  return documents


def _compare_problems(document: Mapping[str, Any]) -> list[str]:
  """Returns what a `t2v-bench-compare/1` document lacks."""
  problems: list[str] = []
  for side in ('reference', 'test'):
    record = document.get(side)
    if not isinstance(record, dict):
      problems.append(f'`{side}` is not an object')
      continue
    for key in ('config_id', 'result_sha256'):
      if not isinstance(record.get(key), str):
        problems.append(f'`{side}.{key}` is not a string')
  top_comparable = document.get('comparable')
  if top_comparable is not None and not isinstance(top_comparable, bool):
    problems.append('`comparable` is not a boolean')
  summary = document.get('summary')
  if not isinstance(summary, dict):
    return problems + ['`summary` is not an object']
  summary_comparable = summary.get('comparable')
  if summary_comparable is not None and not isinstance(
      summary_comparable, bool
  ):
    problems.append('`summary.comparable` is not a boolean')
  if (
      isinstance(top_comparable, bool)
      and isinstance(summary_comparable, bool)
      and top_comparable != summary_comparable
  ):
    problems.append('`comparable` disagrees with `summary.comparable`')
  for key in ('n_clips', 'n_frames', 'n_identical_frames'):
    value = summary.get(key)
    if not _is_count(value):
      problems.append(f'`summary.{key}` is not a count')
  for key, stats_keys in (
      ('psnr_db', ('median', 'min')),
      ('ssim', ('median', 'min')),
  ):
    stats_obj = summary.get(key)
    if not isinstance(stats_obj, dict):
      problems.append(f'`summary.{key}` is not an object')
      continue
    for stat in stats_keys:
      value = stats_obj.get(stat)
      if value is not None and not _is_finite_number(value):
        problems.append(
            f'`summary.{key}.{stat}` is neither a number nor null'
        )
  for key, stats_keys in (
      ('temporal_psnr_db', ('median', 'min')),
      ('temporal_ssim', ('median', 'min')),
      ('flicker_ratio', ('median',)),
  ):
    stats_obj = summary.get(key)
    if stats_obj is None:
      continue
    if not isinstance(stats_obj, dict):
      problems.append(f'`summary.{key}` is not an object or null')
      continue
    for stat in stats_keys:
      value = stats_obj.get(stat)
      if value is not None and not _is_finite_number(value):
        problems.append(
            f'`summary.{key}.{stat}` is neither a number nor null'
        )
  audio = summary.get('audio')
  if audio is not None:
    if not isinstance(audio, dict):
      problems.append('`summary.audio` is not an object or null')
    else:
      for key in ('n_clips', 'n_identical_clips'):
        if (
            key in audio
            and audio[key] is not None
            and not _is_count(audio[key])
        ):
          problems.append(f'`summary.audio.{key}` is not a count')
      for key, stats_keys in (
          ('snr_db', ('median', 'min')),
          ('log_mel_mae_db', ('median', 'max')),
          ('pearson_r', ('median', 'min')),
      ):
        stats_obj = audio.get(key)
        if not isinstance(stats_obj, dict):
          problems.append(f'`summary.audio.{key}` is not an object')
          continue
        for stat in stats_keys:
          value = stats_obj.get(stat)
          if value is not None and not _is_finite_number(value):
            problems.append(
                f'`summary.audio.{key}.{stat}` is neither a number nor null'
            )
  for key in ('parity_level', 'audio_parity_level'):
    value = summary.get(key)
    if value is not None and not isinstance(value, str):
      problems.append(f'`summary.{key}` is neither a string nor null')
  return problems


def _is_comparable(document: Mapping[str, Any]) -> bool:
  """Whether a compare document compares runs under a comparable contract."""
  summary = document['summary']
  if isinstance(summary.get('comparable'), bool):
    return summary['comparable']
  if isinstance(document.get('comparable'), bool):
    return document['comparable']
  return True


def _incomparable_reason(document: Mapping[str, Any]) -> str | None:
  """Returns the reason a compare document is marked not comparable, or None."""
  reason = document['summary'].get('incomparable_reason')
  if reason is None:
    reason = document.get('incomparable_reason')
  return str(reason) if reason else None


def _frames_identical(summary: Mapping[str, Any]) -> bool:
  n_frames = summary.get('n_frames', 0)
  return n_frames > 0 and summary.get('n_identical_frames') == n_frames


def _audio_identical(
    summary: Mapping[str, Any], audio: Mapping[str, Any]
) -> bool:
  """Returns whether audio comparison summary reports bit-identical clips."""
  if summary.get('audio_parity_level') == protocol.PARITY_IDENTICAL:
    return True
  n_clips = audio.get('n_clips')
  if (
      isinstance(n_clips, int)
      and n_clips > 0
      and audio.get('n_identical_clips') == n_clips
  ):
    return True
  return False


def _parity_text(summary: Mapping[str, Any]) -> str:
  """Formats video and audio parity levels for table display."""
  video_level = summary.get('parity_level')
  if (
      video_level is None
      and _is_finite_number(summary['ssim'].get('median'))
      and _is_finite_number(summary['ssim'].get('min'))
  ):
    video_level = protocol.parity_level(summary)
  audio_level = summary.get('audio_parity_level')
  audio = summary.get('audio')
  if audio_level is None and isinstance(audio, Mapping):
    audio_level = protocol.audio_parity_level(audio)
  if video_level and audio_level:
    return f'video {video_level}, audio {audio_level}'
  if video_level:
    return f'video {video_level}'
  if audio_level:
    return f'audio {audio_level}'
  return DASH


def bench_files_id(run: RunRecord) -> str:
  """Identifies the copy of the benchmark files that made a run.

  Args:
    run: The run.

  Returns:
    The first 12 hex digits of the sha256 over the sorted names and sha256
    values in `software.bench_files`, or `'not recorded'` when empty/absent.
  """
  files = run.result['software'].get('bench_files')
  if not files:
    return BENCH_FILES_NOT_RECORDED
  text = json.dumps(sorted(files.items()), separators=(',', ':'))
  return hashlib.sha256(text.encode('utf-8')).hexdigest()[:12]


def _is_count(value: Any) -> bool:
  return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_finite_number(value: Any) -> bool:
  return (
      isinstance(value, (int, float))
      and not isinstance(value, bool)
      and math.isfinite(value)
  )


def _others_moved(run: RunRecord) -> bool:
  """Whether other processes changed the GPU memory during a run."""
  return WARNING_GPU_SHARED_MEMORY_CHANGED in run.result['warnings']


def _write_files(files: Sequence[tuple[str, str]]) -> None:
  """Writes several text files, all of them or none.

  Every file is written under a temporary name first and renamed only when all
  have been written, so that a failure leaves previous files untouched.

  Args:
    files: `(path, text)` of each file.

  Raises:
    OSError: If a directory cannot be created or a file cannot be written.
  """
  temporary_paths: list[str] = []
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
  if result['config']['backend'] == result_mod.BACKEND_TORCH and (
      result['config']['accelerator'].get('transformer') == 'pytorch-eager'
      or str(result['config']['mode']).startswith('eager')
  ):
    return NOT_APPLICABLE
  for name in _TENSORRT_PACKAGES:
    version = software['packages'].get(name)
    if version:
      return f'{version} ({name})'
  return NOT_APPLICABLE


def _group_title(group: tuple[str, str, str]) -> str:
  gpu, model, profile = group
  return f'{gpu}, {model}, {profile}'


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
  """Makes a cell safe inside a Markdown table without re-escaping pipes."""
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


if __name__ == '__main__':
  sys.exit(main())
