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
"""Markdown report and number ledger of the SeedVR2 video benchmark.

  report.py --results PATH [PATH]... [--compare PATH]...
            --out report.md [--ledger report.json] [--include_informal]
            [--claim_text TEXT] [--claim_source TEXT]

Reads every result.json below the --results paths (run directories written by
bench_seedvr2_torch.py and bench_seedvr2_litert.py; `attempts/` directories are
skipped) and the compare__*.json files of compare_videos.py, and writes one
Markdown report.

A row of the report is a configuration on one GPU: backend, mode, variant,
model, profile and environment (config id without cache state). Its cold and
warm runs are joined: the steady-state numbers come from its latest usable warm
run else its latest usable run, and the init times from each cache state. All
formal runs of a configuration are repeats of each other; if their end-to-end
medians differ by more than 3 % the row is marked UNSTABLE and kept out of the
claim section, because the GPU is shared. Runs that are not formal stay out of
the headline tables unless --include_informal is given. A result file that does
not validate is listed as rejected, never dropped.

Peak VRAM above idle is a device-wide figure. For a run that carries the
warning GPU_SHARED_MEMORY_CHANGED (other processes on the GPU moved by more
than 64 MiB while it ran) that figure is not trustworthy, so the report prints
the peak of the benchmark's own processes instead, marked `(own process)`, and
the VRAM table prints `not trustworthy` in place of the above-idle figures of
that run.

Every number in the report is first recorded in the ledger (--ledger, default:
the report path with a .json extension) with the file and JSON pointer of each
value it was computed from and the name of the formula, and the tables are
built from those entries. Formulas:

  identity       the source value
  ms_to_s        source / 1000
  ratio          first source / second source
  spread_pct     (max / min - 1) * 100 over the sources
  per_second     first source / (second source / 1000), first source the count
  ms_to_target   max(0, second source - first source / params.target)
  quoted         a figure quoted from the named document, not measured

Standard library only.

Exit status: 0 success, 2 usage, 3 an input cannot be read or is not what its
schema says, or an output cannot be written (nothing is written then).
"""

import argparse
import collections
from collections.abc import Callable, Iterable, Mapping, Sequence
import dataclasses
import hashlib
import json
import math
import os
import re
import sys
from typing import Any

from litert.vendors.nvidia.benchmark.video.seedvr2 import protocol
from litert.vendors.nvidia.benchmark.video.seedvr2 import result as result_lib

LEDGER_SCHEMA = 'v2v-bench-ledger/1'
COMPARE_SCHEMA = 'v2v-bench-compare/1'
EXIT_OK = 0
EXIT_USAGE = 2
EXIT_FAILED = 3

DEFAULT_CLAIM_TEXT = '2x to 3x end-to-end speedup over PyTorch eager'
DEFAULT_CLAIM_SOURCE = 'benchmark target'
# Formal runs of one configuration may differ by this much in their end-to-end
# median before the row is called unstable.
REPEAT_SPREAD_LIMIT_PCT = 3.0
TARGET_LOW = 2.0
TARGET_HIGH = 3.0
BAND_BELOW = 'below 2x'
BAND_WITHIN = '2x to 3x'
BAND_ABOVE = 'above 3x'

NO_EAGER = 'n/a (no eager row)'
SINGLE_RUN = 'single run'
STATUS_UNSTABLE = 'UNSTABLE'
# Median SSIM against the eager row below which a row did not generate the
# benchmark's clips.
VIDEO_MISMATCH_SSIM = protocol.MISMATCH_SSIM
STATUS_VIDEO_MISMATCH = 'VIDEO MISMATCH'
NO_SPEEDUP_VIDEO_MISMATCH = 'n/a (video mismatch)'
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
FORMULA_PER_SECOND = 'per_second'
FORMULA_MS_TO_TARGET = 'ms_to_target'
FORMULA_QUOTED = 'quoted'

_PARITY_LEVELS = (
    protocol.PARITY_IDENTICAL,
    protocol.PARITY_STRICT,
    protocol.PARITY_LOOSE,
    protocol.PARITY_MISMATCH,
)
_TENSORRT_PACKAGES = ('tensorrt-rtx', 'tensorrt-rtx-cu12', 'tensorrt-rtx-cu13')
_TORCH_ACCELERATORS = frozenset(('pytorch-eager', 'torch.compile'))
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
    result_lib.CACHE_COLD,
    result_lib.CACHE_WARM,
    result_lib.CACHE_NONE,
)
_FORMATS = {
    's': '{:.3f}',
    's2': '{:.2f}',
    'fps': '{:.2f}',
    'ms': '{:.1f}',
    'mib': '{:.0f}',
    'x': '{:.2f}x',
    'db': '{:.2f}',
    'ssim': '{:.4f}',
    'ratio': '{:.3f}',
    'pct': '{:.1f} %',
    'int': '{:d}',
}
_FIXED_CAVEATS = (
    (
        'Deviations from upstream SeedVR2-3B on the PyTorch side: D1 the VAE'
        ' encodes the canonical pre-resized input tensor produced by'
        ' make_video_inputs.py rather than decoding a video file and resizing'
        ' on the device, so every backend receives identical bytes; D2 the DiT'
        ' start noise comes from the canonical CPU-generated noise file, the'
        ' VAE latent uses posterior.mode() by default (deterministic, whereas'
        ' upstream samples; --vae_posterior sample uses mean + std * eps with'
        ' the canonical eps file), and the unused augmentation noise is not'
        ' drawn; D3 --offload none (default, formal) keeps both DiT and VAE'
        ' resident on the GPU and skips upstream per-clip CPU/GPU offloading'
        ' (--offload swap moves only the DiT around sampling; --offload'
        ' upstream reproduces upstream offloading); D4 8-bit conversion and'
        ' file writing are timed separately, writing lossless .npy arrays'
        ' (and optional PNG frames) instead of an mp4 file; D5 one process on'
        ' one GPU loads the models once with MASTER_ADDR=127.0.0.1 and a free'
        ' MASTER_PORT set before torch distributed initialization; D6'
        ' (--dit_weights bf16, formal default) loads the DiT on CPU and casts'
        ' floating-point parameters only to bf16 while keeping RoPE buffers'
        ' in fp32; D8 (--rope_table bounded, formal default) requests axial'
        ' RoPE tables at the clip maxima rather than upstream fixed'
        ' (1024, 128, 128).'
    ),
    (
        'Where flash_attn or apex cannot be imported, the PyTorch driver'
        ' installs equivalent torch-native kernel shims under those names'
        ' before importing upstream (D7); the settings table records which'
        ' attention and normalization kernels ran.'
    ),
    (
        'Memory residency (M14): upstream caches two [1024, 128, 128, 126]'
        ' RoPE tables on GPU (~7.875 GiB each in fp32), which overflows a'
        ' 24 GB GPU; bounding the tables (D8) and keeping DiT parameters in'
        ' bf16 with fp32 RoPE buffers (D6) allows both models to stay'
        ' resident (--offload none) for both formal profiles on 24 GB.'
    ),
    (
        'Speedups compare compute time only (VAE encode + DiT + VAE decode).'
        ' Moving models between devices is reported as offload and is never'
        ' counted for or against a backend.'
    ),
    (
        'End-to-end time is VAE encode plus DiT denoising plus VAE decode, with'
        ' the GPU synchronised at each stage border; it excludes model offload'
        ' moves, conversion to 8-bit frames and disk writes. Statistics are'
        ' over the timed clips; warm-up clips are excluded.'
    ),
    (
        'Peak VRAM above idle is the highest device-wide `memory.used` reported'
        ' by `nvidia-smi` during the run minus the median before the run loaded'
        ' anything. On a shared GPU it includes what other processes allocate'
        ' meanwhile; the VRAM table therefore also gives the peak of the'
        " benchmark's own process and the range of the other processes."
    ),
    (
        "Init times depend on the operating system's page cache, which the"
        ' benchmark does not reset.'
    ),
    (
        'Whether a row generated the right clips is checked only where a'
        ' compare file against the eager row is given (compare_videos.py). A'
        ' row whose median SSIM against eager is below'
        f' {VIDEO_MISMATCH_SSIM:.2f} is marked {STATUS_VIDEO_MISMATCH}:'
        ' unrelated clips and noise score below that value, while valid'
        ' accelerated or quantized runs score well above it. A dash in the'
        ' PSNR, SSIM, temporal SSIM and parity columns means the clips of that'
        ' row were not checked.'
    ),
)


class InputError(Exception):
  """The report cannot be produced from the given inputs."""


def band(ratio: float) -> str:
  """Classifies an unrounded end-to-end speedup ratio against the target band.

  Args:
    ratio: Unrounded speedup ratio (`eager_ms / row_ms`).

  Returns:
    'below 2x' if `ratio < 2.0`, '2x to 3x' if `2.0 <= ratio <= 3.0`, else
    'above 3x'.
  """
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
    return result_lib.cache_owner(self.config_id)

  @property
  def gpu(self) -> str:
    """Name of the GPU the run used."""
    return self.result['gpu']['name'] or UNKNOWN_GPU

  @property
  def ok(self) -> bool:
    """Whether the run succeeded."""
    return self.result['status'] == result_lib.STATUS_OK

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
    warm = [r for r in usable if r.cache_state == result_lib.CACHE_WARM]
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
    """Whether this is the plain PyTorch eager baseline row (no variant)."""
    config = self.representative.config
    return (
        config['backend'] == result_lib.BACKEND_TORCH
        and config['mode'] == 'eager'
        and not config['variant']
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
    value = _apply_formula(formula, values, params)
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
  found: set[str] = set()
  for path in paths:
    if os.path.isfile(path):
      found.add(os.path.abspath(path))
      continue
    if not os.path.isdir(path):
      raise InputError(f'{path}: no such file or directory')
    for root, directory_names, file_names in os.walk(path):
      directory_names[:] = sorted(
          name for name in directory_names if name != result_lib.ATTEMPTS_DIR
      )
      if result_lib.RESULT_NAME in file_names:
        found.add(os.path.abspath(os.path.join(root, result_lib.RESULT_NAME)))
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
  found: set[str] = set()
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
      rejected: Sequence[tuple[str, str]] = (),
      compares: Mapping[str, Mapping[str, Any]] | None = None,
      include_informal: bool = False,
      claim_text: str = DEFAULT_CLAIM_TEXT,
      claim_source: str = DEFAULT_CLAIM_SOURCE,
      created_utc: str = '',
      inputs: Mapping[str, Sequence[str]] | None = None,
  ):
    """Initializes the instance.

    Args:
      runs: The valid results.
      rejected: `(path, findings)` of result files that did not validate.
      compares: Compare documents by path.
      include_informal: Let informal runs supply numbers.
      claim_text: The claim the measured speedups are set against.
      claim_source: Who made the claim.
      created_utc: Generation time; defaults to current UTC time.
      inputs: The command-line paths, by option name (`results`, `compare`).
    """
    self._runs = sorted(runs, key=RunRecord.sort_key)
    self._rejected = list(rejected)
    self._compares: Mapping[str, Mapping[str, Any]] = (
        compares if compares is not None else {}
    )
    self._include_informal = include_informal
    self._claim_text = claim_text
    self._claim_source = claim_source
    self._created_utc = created_utc or result_lib.utc_now()
    self._inputs: Mapping[str, Sequence[str]] = (
        inputs if inputs is not None else {'results': (), 'compare': ()}
    )
    documents: dict[str, Any] = {run.path: run.result for run in self._runs}
    documents.update(self._compares)
    self.ledger = Ledger(documents)
    by_row: collections.defaultdict[tuple[str, str], list[RunRecord]] = (
        collections.defaultdict(list)
    )
    for run in self._runs:
      by_row[(run.gpu, run.row_id)].append(run)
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
    """Returns the ledger as a `v2v-bench-ledger/1` document."""
    return {
        'schema': LEDGER_SCHEMA,
        'created_utc': self._created_utc,
        'formulas': {
            FORMULA_IDENTITY: 'the source value',
            FORMULA_MS_TO_S: 'source / 1000',
            FORMULA_RATIO: 'first source / second source',
            FORMULA_SPREAD_PCT: '(max / min - 1) * 100 over the sources',
            FORMULA_PER_SECOND: (
                'first source / (second source / 1000), first source the count'
            ),
            FORMULA_MS_TO_TARGET: (
                'max(0, second source - first source / params.target)'
            ),
            FORMULA_QUOTED: (
                'a figure quoted from the named document, not measured'
            ),
        },
        'entries': self.ledger.entries,
    }

  # Grouping.

  def _group_key(self, row: Row) -> tuple[str, str, str]:
    config = row.representative.config
    return (row.gpu, config['model'], config['profile'])

  def _groups(self) -> list[tuple[tuple[str, str, str], list[Row]]]:
    groups: collections.defaultdict[tuple[str, str, str], list[Row]] = (
        collections.defaultdict(list)
    )
    for row in self._rows:
      groups[self._group_key(row)].append(row)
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
    """Finds the plain eager row to compare `row` against.

    Args:
      row: The row being compared.
      rows: Candidate rows in the same group.

    Returns:
      The matching plain eager row with a steady run (preferring the same
      environment), or None if no such eager row exists in `rows`.
    """
    candidates = [r for r in rows if r.is_eager and r.steady is not None]
    if not candidates:
      return None
    env_name = row.representative.config['env_name']
    same_env = [
        r for r in candidates if r.representative.config['env_name'] == env_name
    ]
    return (same_env or candidates)[0]

  # Sections.

  def _header(self) -> None:
    formal = sum(1 for run in self._runs if run.formal)
    informal = sum(1 for run in self._runs if run.ok and not run.formal)
    failed = sum(1 for run in self._runs if not run.ok)
    self._lines += [
        '# SeedVR2 video benchmark report',
        '',
        f'Generated: {self._created_utc}',
        '',
        f'- Results: {_code_list(self._inputs.get("results", ()))}',
        f'- Compare files: {_code_list(self._inputs.get("compare", ()))}',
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
    """Appends the headline table section for one `(gpu, model, profile)` group.

    Args:
      group: `(gpu, model, profile)` key for the section title.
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
          'end to end s/clip (median)',
          'min - max',
          'n',
          'VAE encode ms',
          'DiT ms',
          'VAE decode ms',
          'offload s/clip',
          'wall s/clip',
          'output frames/s',
          'speedup vs eager (end to end)',
          'speedup vs eager (DiT)',
          'init cold s',
          'init warm s',
          'peak VRAM above idle MiB',
          'PSNR vs eager dB (median, min)',
          'SSIM vs eager (median, min)',
          'temporal SSIM vs eager (median)',
          'parity',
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
    """Builds the formatted headline table cells for one row.

    Args:
      section: Report section name recorded in the ledger.
      row: The row to format.
      rows: All shown rows in the same group (for eager baseline lookup).

    Returns:
      The formatted cell strings in headline column order.
    """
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

    def speedup(column: str, pointer: str) -> str:
      if mismatch:
        return NO_SPEEDUP_VIDEO_MISMATCH
      if steady is None:
        return DASH
      if baseline is None or baseline.steady is None:
        return NO_EAGER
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
    if steady is None:
      output_fps = DASH
    else:
      output_fps = ledger.cell(
          section,
          row_id,
          'output frames/s',
          [
              (steady.path, '/config/frames'),
              (steady.path, '/summary/e2e_ms/median'),
          ],
          FORMULA_PER_SECOND,
          'fps',
      )
    minimum = steady_cell(
        'end to end s/clip (min)', '/summary/e2e_ms/min', FORMULA_MS_TO_S, 's'
    )
    maximum = steady_cell(
        'end to end s/clip (max)', '/summary/e2e_ms/max', FORMULA_MS_TO_S, 's'
    )
    psnr, ssim_text, temporal_ssim, parity = self._agreement_cells(
        section, row, rows
    )
    if steady is None or steady.result['summary'].get('offload_ms') is None:
      offload_cell = DASH
    else:
      offload_cell = steady_cell(
          'offload s/clip', '/summary/offload_ms/median', FORMULA_MS_TO_S, 's'
      )
    if steady is None or steady.result['summary'].get('wall_ms') is None:
      wall_cell = DASH
    else:
      wall_cell = steady_cell(
          'wall s/clip', '/summary/wall_ms/median', FORMULA_MS_TO_S, 's'
      )
    return [
        row.label,
        steady_cell(
            'end to end s/clip (median)',
            '/summary/e2e_ms/median',
            FORMULA_MS_TO_S,
            's',
        ),
        DASH if steady is None else f'{minimum} - {maximum}',
        steady_cell(
            'end to end s/clip (n)',
            '/summary/e2e_ms/n',
            FORMULA_IDENTITY,
            'int',
        ),
        steady_cell(
            'VAE encode ms',
            '/summary/vae_encode_ms/median',
            FORMULA_IDENTITY,
            'ms',
        ),
        steady_cell(
            'DiT ms',
            '/summary/dit_ms/median',
            FORMULA_IDENTITY,
            'ms',
        ),
        steady_cell(
            'VAE decode ms',
            '/summary/vae_decode_ms/median',
            FORMULA_IDENTITY,
            'ms',
        ),
        offload_cell,
        wall_cell,
        output_fps,
        speedup('speedup vs eager (end to end)', '/summary/e2e_ms/median'),
        speedup('speedup vs eager (DiT)', '/summary/dit_ms/median'),
        init('init cold s', result_lib.CACHE_COLD),
        init('init warm s', result_lib.CACHE_WARM),
        peak_vram,
        psnr,
        ssim_text,
        temporal_ssim,
        parity,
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
    """Finds the compare document of `row` against an eager row of its group.

    Args:
      row: The row to look up a comparison for.
      rows: Rows in the same group.

    Returns:
      `(path, document)` for the matching compare file (preferring the steady
      run), or None if no compare document matches `row` against an eager row
      in `rows`.
    """
    # Runs are identified by the sha256 of their result file, which the compare
    # document records; a configuration id alone does not tell repeats or GPUs
    # apart.
    eager_sha256: set[str] = set()
    for r in rows:
      if r.is_eager:
        for run in r.runs:
          eager_sha256.add(run.sha256)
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

  def _video_mismatch(self, row: Row, rows: Sequence[Row]) -> bool:
    """Checks whether a compare file shows a row's clips do not match eager.

    Args:
      row: The row to check.
      rows: Rows in the same group.

    Returns:
      True if `row` is non-eager with a steady run and a compare file against
      an eager row whose median SSIM is below `VIDEO_MISMATCH_SSIM`, else
      False.
    """
    if row.is_eager or row.steady is None:
      return False
    found = self._compare_for(row, rows)
    if found is None:
      return False
    median = found[1]['summary']['ssim']['median']
    return _is_finite_number(median) and median < VIDEO_MISMATCH_SSIM

  def _agreement_cells(
      self, section: str, row: Row, rows: Sequence[Row]
  ) -> tuple[str, str, str, str]:
    """Formats the PSNR, SSIM, temporal SSIM, and parity cells for a row.

    Args:
      section: Report section name recorded in the ledger.
      row: The row to format.
      rows: Rows in the same group.

    Returns:
      `(psnr_cell, ssim_cell, temporal_ssim_cell, parity_cell)`.
    """
    found = self._compare_for(row, rows)
    if found is None:
      return DASH, DASH, DASH, DASH
    path, document = found
    summary = document['summary']
    psnr_stats = summary['psnr_db']
    if psnr_stats is None:
      all_identical = (
          summary['n_frames'] > 0
          and summary['n_identical_frames'] == summary['n_frames']
      )
      psnr_cell = 'identical' if all_identical else DASH
    else:
      psnr_parts = [
          self.ledger.cell(
              section,
              row.name,
              f'psnr_db vs eager ({statistic})',
              [(path, f'/summary/psnr_db/{statistic}')],
              FORMULA_IDENTITY,
              'db',
          )
          for statistic in ('median', 'min')
      ]
      psnr_cell = (
          'identical' if psnr_parts == [DASH, DASH] else ', '.join(psnr_parts)
      )
    ssim_parts = [
        self.ledger.cell(
            section,
            row.name,
            f'ssim vs eager ({statistic})',
            [(path, f'/summary/ssim/{statistic}')],
            FORMULA_IDENTITY,
            'ssim',
        )
        for statistic in ('median', 'min')
    ]
    ssim_cell = DASH if ssim_parts == [DASH, DASH] else ', '.join(ssim_parts)
    temporal_stats = summary['temporal_ssim']
    if temporal_stats is None:
      temporal_cell = DASH
    else:
      temporal_cell = self.ledger.cell(
          section,
          row.name,
          'temporal_ssim vs eager (median)',
          [(path, '/summary/temporal_ssim/median')],
          FORMULA_IDENTITY,
          'ssim',
      )
    parity_cell = str(summary['parity_level'])
    return psnr_cell, ssim_cell, temporal_cell, parity_cell

  def _claim_section(self) -> None:
    """Appends the claim and target band section."""
    section = 'Claim and target band'
    lines = [
        f'## {section}',
        '',
        f'Claim ({self._claim_source}): {self._claim_text}.',
        '',
        (
            f'Target band: {TARGET_LOW:.0f}x to {TARGET_HIGH:.0f}x end-to-end'
            ' speedup over PyTorch eager (classified from the unrounded ratio;'
            ' `ms to reach 2x = max(0, row_ms - eager_ms / 2)`):'
        ),
        '',
    ]
    table: list[list[str]] = []
    notes: list[str] = []
    for group, rows in self._groups():
      shown = self._shown(rows)
      for row in shown:
        if row.is_eager or row.steady is None:
          continue
        title = f'{_group_title(group)}: {row.label}'
        if self._video_mismatch(row, shown):
          notes.append(
              f'- {title}: left out, {STATUS_VIDEO_MISMATCH} (median SSIM'
              f' against the eager row below {VIDEO_MISMATCH_SSIM:.2f}; its'
              " clips do not match the eager row's)."
          )
          continue
        baseline = self._eager_baseline(row, shown)
        if baseline is None or baseline.steady is None:
          notes.append(f'- {title}: {NO_EAGER}.')
          continue
        unstable = [r.label for r in (row, baseline) if r.unstable]
        if unstable:
          notes.append(
              f'- {title}: left out, {STATUS_UNSTABLE} ({", ".join(unstable)};'
              ' formal runs differ by more than'
              f' {REPEAT_SPREAD_LIMIT_PCT:.0f} %).'
          )
          continue
        row_ms = self.ledger.cell(
            section,
            row.name,
            'end to end ms (median)',
            [(row.steady.path, '/summary/e2e_ms/median')],
            FORMULA_IDENTITY,
            'ms',
        )
        speedup_e2e = self.ledger.cell(
            section,
            row.name,
            'speedup vs eager (end to end)',
            [
                (baseline.steady.path, '/summary/e2e_ms/median'),
                (row.steady.path, '/summary/e2e_ms/median'),
            ],
            FORMULA_RATIO,
            'x',
        )
        row_band = (
            band(self.ledger.entries[-1]['value'])
            if speedup_e2e != DASH
            else DASH
        )
        speedup_dit = self.ledger.cell(
            section,
            row.name,
            'speedup vs eager (DiT)',
            [
                (baseline.steady.path, '/summary/dit_ms/median'),
                (row.steady.path, '/summary/dit_ms/median'),
            ],
            FORMULA_RATIO,
            'x',
        )
        ms_to_2x = self.ledger.cell(
            section,
            row.name,
            'ms to reach 2x',
            [
                (baseline.steady.path, '/summary/e2e_ms/median'),
                (row.steady.path, '/summary/e2e_ms/median'),
            ],
            FORMULA_MS_TO_TARGET,
            'ms',
            params={'target': TARGET_LOW},
        )
        single = [r.label for r in (row, baseline) if len(r.formal_runs) < 2]
        note = f'{SINGLE_RUN}: {", ".join(single)}' if single else 'ok'
        table.append([
            _group_title(group),
            row.label,
            baseline.label,
            row_ms,
            speedup_e2e,
            speedup_dit,
            row_band,
            ms_to_2x,
            note,
        ])
    if table:
      lines += _table(
          [
              'group',
              'configuration',
              'baseline',
              'end to end ms (median)',
              'speedup vs eager (end to end)',
              'speedup vs eager (DiT)',
              'band',
              'ms to reach 2x',
              'note',
          ],
          table,
      )
      if notes:
        lines += [''] + notes
    elif notes:
      lines += notes
    else:
      lines.append('- No row with a formal run besides eager.')
    self._lines += lines + ['']

  def _settings_table(
      self, group: tuple[str, str, str], rows: Sequence[Row]
  ) -> None:
    """Appends the fair-comparison settings table for one group.

    Args:
      group: `(gpu, model, profile)` key for the section title.
      rows: Rows belonging to `group`.
    """
    section = f'Fair-comparison settings: {_group_title(group)}'
    self._lines += [f'## {section}', '']
    names: list[tuple[str, str]] = []
    for part in ('precision', 'accelerator'):
      names += [(part, stage) for stage in result_lib.STAGE_KEYS]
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
        ('steps', '/config/steps'),
        ('frames', '/config/frames'),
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
            _cell_text(', '.join(row.representative.config['deviations']))
            or 'none'
            for row in rows
        ]
    )
    table.append(
        ['torch version']
        + [
            row.representative.result['software']['packages'].get('torch')
            or NOT_APPLICABLE
            for row in rows
        ]
    )
    table.append(
        ['TensorRT-RTX version']
        + [_tensorrt_version(row.representative.result) for row in rows]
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
    """Appends the software versions and loaded libraries section."""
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
            ' the names and sha256 of its `.py` files'
            ' (`software.bench_files` of the result);'
            f' `{BENCH_FILES_NOT_RECORDED}` when empty.'
        ),
        '',
    ]
    self._lines += lines

  def _init_table(self) -> None:
    """Appends the initialization timing table section."""
    section = 'Init'
    table = []
    for row in self._rows:
      for cache_state in _CACHE_ORDER:
        run = row.latest_usable(cache_state)
        if run is None:
          continue
        cells = [row.gpu, f'`{row.row_id}`', cache_state]
        for phase in result_lib.INIT_KEYS:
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
          + [f'{phase[:-3]} s' for phase in result_lib.INIT_KEYS],
          table,
      )
    else:
      self._lines.append('No run to show.')
    self._lines.append('')

  def _vram_table(self) -> None:
    """Appends the VRAM usage table section."""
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
    """Appends the video agreement comparison table section."""
    section = 'Video agreement'
    self._lines += [f'## {section}', '']
    if not self._compares:
      self._lines += ['No compare files were given.', '']
      return
    table = []
    for path, document in sorted(self._compares.items()):
      row_name = os.path.basename(path)
      summary = document['summary']
      test_id = document['test']['config_id']
      ref_id = document['ref']['config_id']
      cells = [f'`{test_id}`', f'`{ref_id}`']
      for column, pointer, fmt in (
          ('clips', '/summary/n_clips', 'int'),
          ('frames', '/summary/n_frames', 'int'),
          ('identical frames', '/summary/n_identical_frames', 'int'),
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
      if summary['psnr_db'] is None:
        cells += [DASH, DASH]
      else:
        for column, pointer in (
            ('PSNR dB (median)', '/summary/psnr_db/median'),
            ('PSNR dB (min)', '/summary/psnr_db/min'),
        ):
          cells.append(
              self.ledger.cell(
                  section,
                  row_name,
                  column,
                  [(path, pointer)],
                  FORMULA_IDENTITY,
                  'db',
              )
          )
      for column, pointer in (
          ('SSIM (median)', '/summary/ssim/median'),
          ('SSIM (min)', '/summary/ssim/min'),
      ):
        cells.append(
            self.ledger.cell(
                section,
                row_name,
                column,
                [(path, pointer)],
                FORMULA_IDENTITY,
                'ssim',
            )
        )
      if summary['temporal_ssim'] is None:
        cells.append(DASH)
      else:
        cells.append(
            self.ledger.cell(
                section,
                row_name,
                'temporal SSIM (median)',
                [(path, '/summary/temporal_ssim/median')],
                FORMULA_IDENTITY,
                'ssim',
            )
        )
      if summary['flicker_ratio'] is None:
        cells.append(DASH)
      else:
        cells.append(
            self.ledger.cell(
                section,
                row_name,
                'flicker ratio (median)',
                [(path, '/summary/flicker_ratio/median')],
                FORMULA_IDENTITY,
                'ratio',
            )
        )
      cells.append(str(summary['parity_level']))
      strips = _contact_strips(path, test_id, ref_id)
      cells.append(
          ', '.join(f'`{strip}`' for strip in strips)
          if strips
          else NOT_APPLICABLE
      )
      cells.append(f'`{path}`')
      table.append(cells)
    self._lines += _table(
        [
            'test',
            'reference',
            'clips',
            'frames',
            'identical frames',
            'PSNR dB (median)',
            'PSNR dB (min)',
            'SSIM (median)',
            'SSIM (min)',
            'temporal SSIM (median)',
            'flicker ratio (median)',
            'parity',
            'contact strips',
            'file',
        ],
        table,
    )
    self._lines += [
        '',
        (
            'PSNR is over the frames that are not identical; a dash means all'
            ' frames are identical. Temporal SSIM and flicker ratio are a dash'
            ' for one-frame clips (or when reference flicker is zero).'
        ),
        '',
    ]

  def _repeats_table(self) -> None:
    """Appends the formal repeat runs table section."""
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
    """Appends the fixed and data-derived caveats section."""
    lines = ['## Caveats', '']
    lines += [f'- {text}' for text in _FIXED_CAVEATS]
    lines += ['', '### From the data', '']
    data_lines = []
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
            ' per-clip times are not comparable.'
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
          content_id_set.add(str(run.result['inputs']['content_id']))
      content_ids = sorted(content_id_set)
      if len(content_ids) > 1:
        data_lines.append(
            f'- {title}: rows were generated from different inputs'
            f' (content_id {", ".join(content_ids)}); their clips and timings'
            ' are not comparable.'
        )
      posterior_set: set[str] = set()
      for row in rows:
        for run in row.usable:
          posterior = run.config['settings'].get('vae_posterior')
          if posterior is not None:
            posterior_set.add(str(posterior))
      posteriors = sorted(posterior_set)
      if len(posteriors) > 1:
        data_lines.append(
            f'- {title}: rows use different vae_posterior settings:'
            f' {", ".join(posteriors)}; their clips are not comparable.'
        )
    lines += data_lines or ['- Nothing to note.']
    self._lines += lines + ['']

  def _sources(self) -> None:
    """Appends the input files and sha256 digests section."""
    lines = ['## Sources', '']
    table = [[f'`{run.path}`', run.sha256] for run in self._runs]
    for path in sorted(self._compares):
      digest = (
          protocol.sha256_file(path)
          if os.path.isfile(path)
          else NOT_APPLICABLE
      )
      table.append([f'`{path}`', digest])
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
  """Writes the report and its ledger.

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
    InputError: If an input path does not exist, a compare file cannot be read
      or lacks what the report reads from it, or the two output paths are the
      same file.
    OSError: If an output cannot be written; neither file is replaced then.
  """
  runs = []
  rejected = []
  for path in find_result_files(results):
    try:
      result = result_lib.load_result(path)
    except (ValueError, OSError) as e:
      rejected.append((path, str(e)))
      continue
    runs.append(RunRecord(path, protocol.sha256_file(path), result))
  compares = _load_documents(
      find_json_files(compare, 'compare__'), COMPARE_SCHEMA, _compare_problems
  )
  report = Report(
      runs=runs,
      rejected=rejected,
      compares=compares,
      include_informal=include_informal,
      claim_text=claim_text,
      claim_source=claim_source,
      created_utc=result_lib.utc_now(),
      inputs={
          'results': list(results),
          'compare': list(compare),
      },
  )
  text = report.build()
  ledger_path = ledger or default_ledger_path(out)
  if os.path.realpath(ledger_path) == os.path.realpath(out):
    raise InputError(f'{out}: the report and the ledger are the same file')
  ledger_text = (
      json.dumps(report.ledger_document(), indent=2, allow_nan=False) + '\n'
  )
  _write_files([(out, text), (ledger_path, ledger_text)])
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
  except (InputError, OSError) as e:
    print(f'report: error: {e}', file=sys.stderr)
    return EXIT_FAILED
  print(f'REPORT {out}')
  print(f'LEDGER {ledger}')
  return EXIT_OK


def _apply_formula(
    formula: str,
    values: Sequence[Any],
    params: Mapping[str, Any] | None,
) -> float | int | None:
  """Computes a ledger value from its source values.

  Args:
    formula: Formula name from the module's `FORMULA_*` constants.
    values: Resolved numeric source values.
    params: Optional formula parameters (used by `ms_to_target`).

  Returns:
    The computed value, or None when `ratio`, `spread_pct`, or `per_second`
    would divide by zero.

  Raises:
    InputError: If `formula` is unknown or `ms_to_target` lacks a positive
      finite `params.target`.
  """
  match formula:
    case 'identity':
      return values[0]
    case 'ms_to_s':
      return values[0] / 1000.0
    case 'ratio':
      return values[0] / values[1] if values[1] else None
    case 'spread_pct':
      return (max(values) / min(values) - 1.0) * 100.0 if min(values) else None
    case 'per_second':
      return values[0] / (values[1] / 1000.0) if values[1] else None
    case 'ms_to_target':
      target: Any = params.get('target') if params else None
      if not _is_finite_number(target) or target <= 0:
        raise InputError(
            f'{FORMULA_MS_TO_TARGET} needs positive params.target, got'
            f' {target!r}'
        )
      return max(0.0, values[1] - values[0] / target)
    case _:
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
        document = protocol.loads_strict_json(f.read())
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
  for key in ('n_clips', 'n_frames', 'n_identical_frames'):
    value = summary.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
      problems.append(f'`summary.{key}` is not a count')
  ssim_stats = summary.get('ssim')
  if not isinstance(ssim_stats, dict):
    problems.append('`summary.ssim` is not an object')
  else:
    for statistic in ('median', 'min'):
      if statistic not in ssim_stats:
        problems.append(f'`summary.ssim.{statistic}` is missing')
      else:
        value = ssim_stats[statistic]
        if value is not None and not _is_finite_number(value):
          problems.append(
              f'`summary.ssim.{statistic}` is neither a number nor null'
          )
  for key, required_stats in (
      ('psnr_db', ('median', 'min')),
      ('temporal_ssim', ('median',)),
      ('flicker_ratio', ('median',)),
  ):
    if key not in summary:
      problems.append(f'`summary.{key}` is missing')
      continue
    stats_obj = summary[key]
    if stats_obj is None:
      continue
    if not isinstance(stats_obj, dict):
      problems.append(f'`summary.{key}` is neither an object nor null')
      continue
    for statistic in required_stats:
      if statistic not in stats_obj:
        problems.append(f'`summary.{key}.{statistic}` is missing')
      else:
        value = stats_obj[statistic]
        if value is not None and not _is_finite_number(value):
          problems.append(
              f'`summary.{key}.{statistic}` is neither a number nor null'
          )
  parity = summary.get('parity_level')
  if parity not in _PARITY_LEVELS:
    problems.append(
        f'`summary.parity_level` is {parity!r}, expected one of'
        f' {list(_PARITY_LEVELS)}'
    )
  return problems


def bench_files_id(run: RunRecord) -> str:
  """Identifies the copy of the benchmark files that made a run.

  Args:
    run: The run.

  Returns:
    The first 12 hex digits of the sha256 over the sorted names and sha256
    values in `software.bench_files`, or 'not recorded' for a result that has
    no such record.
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


def _others_moved(run: RunRecord) -> bool:
  """Whether other processes changed the GPU memory during a run."""
  return WARNING_GPU_SHARED_MEMORY_CHANGED in run.result['warnings']


def _write_files(files: Sequence[tuple[str, str]]) -> None:
  """Writes several text files, all of them or none.

  Every file is written under a temporary name first and renamed only when all
  have been written, so that a failure leaves the previous files as they were.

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
  accelerators = result['config']['accelerator']
  if accelerators and all(
      value in _TORCH_ACCELERATORS for value in accelerators.values()
  ):
    return NOT_APPLICABLE
  for name in _TENSORRT_PACKAGES:
    version = software['packages'].get(name)
    if version:
      return f'{version} ({name})'
  return NOT_APPLICABLE


def _contact_strips(
    compare_path: str, test_config_id: str, ref_config_id: str
) -> list[str]:
  """Returns sorted contact strip paths next to a compare file."""
  directory = os.path.dirname(compare_path)
  if not os.path.isdir(directory):
    return []
  prefix = f'strip__{test_config_id}__vs__{ref_config_id}__clip'
  return sorted(
      os.path.join(directory, name)
      for name in os.listdir(directory)
      if name.startswith(prefix) and name.endswith('.png')
  )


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
  """Escapes a cell for Markdown tables so nothing ends the cell or row.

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


if __name__ == '__main__':
  sys.exit(main())
