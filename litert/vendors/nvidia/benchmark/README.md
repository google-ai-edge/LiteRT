# NVIDIA TensorRT-RTX measurements

Performance and evaluation measurements of LiteRT-LM on LiteRT's NVIDIA (TensorRT-RTX)
backend against llama.cpp: Gemma 4 E2B, E4B, 12B and 26B-A4B, and Qwen 3.8 27B, on the
RTX 5080 (native Windows, and WSL2 Linux on the same host) and the RTX Spark N1X (native
Windows ARM64). These files live in `litert/vendors/nvidia/benchmark/` beside LiteRT's own
`env.sh`, `build.sh`, `bench.sh`, `matrix.sh`, `report.py` and `prompts/`; in the staging
repository outside that tree, `env.sh` is a shim that forwards to LiteRT's
([The merge into LiteRT](#the-merge-into-litert)).

Two parts, kept apart:

- **Generation** runs the models and writes run directories into a machine's cache. LiteRT's
  own `bench.sh` / `matrix.sh` on Linux, `windows/bench.tool` / `windows/matrix.tool` on native
  Windows; `llama/` for llama.cpp; `eval/` for LiveCodeBench and GPQA. Nothing generated is
  tracked.
- **Processing** turns the cached runs into the tables under `google/`: `report/tables.tool`
  (performance) and `report/eval.tool` (evaluations). It is deterministic over the cache, so
  running it again without new runs reproduces the same files; a new run replaces the cell it
  measures.

| Tracked | Role |
|---|---|
| `models.json`, `workloads.json`, `platforms.json` | the models, the workload presets (bench.sh's), the measured platforms |
| `report/runs.tool`, `report/tables.tool`, `report/eval.tool` | processing |
| `windows/build.ps1`, `windows/common.tool`, `windows/bench.tool`, `windows/matrix.tool`, `windows/config.example.json` | native Windows: the build and the generation (x64 and ARM64) |
| `llama/env.sh`, `llama/bench.sh`, `llama/serve.sh`, `llama/matrix.sh`, `llama/client.tool` | llama.cpp generation on Linux |
| `llama/bench.tool`, `llama/matrix.tool` | llama.cpp generation on native Windows |
| `llama/report.tool` | the llama.cpp run parser (LiteRT's `report.py` parses LiteRT runs) |
| `llama/repack_mobile_qat.tool` | the E2B/E4B comparison GGUFs: TQ2_0 repacked to Q2_0 for the CUDA backend |
| `eval/lcb/*`, `eval/gpqa/*` | LiveCodeBench v6 and GPQA Diamond: fetch, select, run, grade |
| `google/<platform>/*.md`, `google/lcb/*.md`, `google/gpqa/*.md` | the generated tables |
| `test_tables.tool` | tests of the processing on synthetic runs (`python3 test_tables.tool`) |
| `env.sh`, `env.local.sh.example` | staging only: the shim, and a machine's Linux paths |

`.tool` files are Python; run them with `python3 file.tool` (`python file.tool` on Windows).

## Platforms

| Id (`platforms.json`) | Machine | Generation | Host memory counter |
|---|---|---|---|
| `5080` | RTX 5080, native Windows x64 (cuda-wsl's host) | `windows/*.tool` | peak working set |
| `5080_wsl` | RTX 5080, WSL2 Linux on the same host | `bench.sh`, `llama/*.sh` | GNU time's peak RSS |
| `rtx_spark` | RTX Spark N1X, native Windows ARM64 | `windows/*.tool` | peak working set |
| `m3_ultra` | Apple M3 Ultra, macOS (Metal) | `bench.sh --backend gpu`, `llama/*.sh` | GNU time's peak RSS |

## Setup

**Linux (WSL).** LiteRT's `benchmark/env.local.sh` names the machine's paths (`env.local.sh.example`
lists them, the `LLAMA_*` ones included). Build with LiteRT's `build.sh`; the llama.cpp
binaries come from a checkout at `LLAMA_CPP_DIR`.

**macOS (Apple silicon).** There is no NVIDIA device: `bench.sh` runs LiteRT-LM's GPU backend
(ML Drift on Metal, `--backend gpu`, the default there) and `llama/` runs llama.cpp's Metal
backend (a checkout built with `-DGGML_METAL=ON`), with the same models, workloads and flags.
The scripts need Homebrew's `bash`, `coreutils` and `gnu-time`. `build.sh` builds the CLI with
`--//runtime/executor:gpu_accelerator=metal` (`LITERT_BENCH_GPU_ACCELERATOR=webgpu` for
LiteRT-LM's default accelerator on macOS) against this LiteRT tree and, with `ML_DRIFT_DIR`
set, that ML Drift checkout, whose commit joins the build id. `LITERT_BENCH_MODEL_26B` (and
`_E2B`, `_E4B`, `_12B`) names a profile's litertlm file where it is not under
`LITERT_BENCH_MODELS`. Memory is unified, so there is no device memory column: the process's
peak RSS is the figure, and `gpu.tsv` is not written.

**Windows.** Copy `windows/config.example.json` to `windows/config.json` (not tracked) and set
the runtime directory (the CLI and the two NVIDIA plugin libraries, `.dll` or `.so` names; a
`BUILD_ID` file there names the build, else the binaries' digest does), the SDK `bin`
directories (TensorRT-RTX, the CUDA runtime), the state root, the checkouts, the model files
and the llama.cpp release. `python windows/common.tool check` prints the host's state and fails
when another benchmark runs (or, with `host.require_ac`, off AC power). `powershell -ExecutionPolicy
Bypass -File windows\build.ps1` is `build.sh`: it builds the two plugins and the CLI with Bazel from
the configured checkouts (the `build` section names the machine's Bazel, its MSVC environment
script and architecture, the SDKs and each tree's Bazel arguments; `config.example.json` shows an
x64 machine) and stages them into `runtime_dir` with `BUILD_ID` and a `build.json` record. The
plugins are built in LiteRT's own workspace (the `litert` step; LiteRT-LM's workspace defines no
CUDA repository), the CLI in LiteRT-LM's. LiteRT-LM's `.bazelrc` builds on Windows with symlinks
and runfiles trees, which needs Developer Mode and `LongPathsEnabled` on the host (a build tool's
path exceeds 260 characters); a host without them passes `--nowindows_enable_symlinks` and
`--noenable_runfiles`, which works only with rules_python's manifest-only bootstrap patched in.
The `litert_lm` step passes `--define=litert_webgpu_dawn_dynamic_loader=false`: LiteRT's Dawn
rules link a dynamic loader by default, and LiteRT-LM's workspace also links its prebuilt Dawn
into the CLI, so on Windows the linker finds every `wgpu` symbol twice (LNK2005) without it.
The host needs a `python3` on PATH: LiteRT's genrule
`ml_drift_delegate/delegate/serialization_weight_cache:generate_build_identifier` runs it from Git
Bash, so a Python that installs only `python.exe` needs a shim (a shell script that execs
`python.exe "$@"`) outside the directories Bazel reads as inputs (in the CUDA toolkit's `bin` it
reruns the CUDA kernels' build).

Host preparation stays outside the runners: on the 5080 the owner's `benchmark` shell
preparation (High Performance, ASUS Profile 1, the cleanup allowlist) before a formal batch;
on the RTX Spark, AC power and the Best performance overlay, nothing else running (the CPU
and the GPU share one power budget, so a download or a build lowers GPU clocks), and
`--cooldown 55` so every run starts at most at 55 °C. The runners record the host's state in
each run's `meta.json`; `host_mode` (environment `CI_HOST_MODE`) says what was prepared.

## Generate

One matrix invocation writes one batch directory under the machine's measured-run cache:
`$LITERT_BENCH_ROOT/measured/<batch>` on Linux, `<state_root>/measured/<batch>` on Windows.
Diagnostic runs go elsewhere (`--out` is free); only what is under `measured/` reaches the
tables.

```sh
# Linux: LiteRT, then llama.cpp (one GPU job at a time)
"$BENCH/matrix.sh" "$LITERT_BENCH_ROOT/measured/matrix_$(date -u +%Y%m%dT%H%M%S)" e2b e4b 12b 26b
llama/matrix.sh    "$LITERT_BENCH_ROOT/measured/llama_$(date -u +%Y%m%dT%H%M%S)" e2b e4b 12b 26b
```

```powershell
# Windows: build once per change of the trees, then LiteRT and llama.cpp
powershell -ExecutionPolicy Bypass -File windows\build.ps1
python windows/matrix.tool C:\state\measured\matrix_20261108 e2b e4b 12b 26b --llama --cooldown 55
```

A single measurement is `bench.sh` / `windows/bench.tool --model M --workload W --metric
latency|memory|verify|cold [--mtp] [--prompt-file F]`, the same flags on both. The cold
metric starts from an empty cache pool; the other metrics reuse the pool of the model and
build, and each configuration a pool has not compiled yet (context capacity, prefill sizes and
signatures, speculative decoding, extra flags) is prepared first by a separate one-iteration run
that is never reported (`prepare.*` in the run directory; a marker under the pool's `prepared/`):
the process that compiles a configuration's engines reads low (E4B's 8k prefill 14,357 tokens/s
against 16,500 from warm caches).

A run directory holds `meta.json` (the workload, the command, the build ids, the host),
`cli.log` (the CLI's output; its benchmark report is the data), `time.txt` (GNU time) or
`time.json` (wall time and the process's peak working set and commit), and `gpu.tsv` (the
device's memory in use, sampled every 100 ms, for the memory and cold metrics). llama.cpp runs
hold llama-bench's JSON (`pp.json`, `tg.json`, `mem.json`) or the server's completions
(`client.N.json`) and start-to-ready times (`server/serve.json`, `cold/`, `warm/`).

## Process

```sh
python3 report/tables.tool --platform 5080_wsl --runs "$LITERT_BENCH_ROOT/measured"
python3 report/eval.tool --platform 5080_wsl --lcb "$LITERT_BENCH_ROOT/eval/lcb/runs" --gpqa "$LITERT_BENCH_ROOT/eval/gpqa/runs"
```

(`--bench-dir` names LiteRT's benchmark directory when `report.py` is not beside this one.)
`tables.tool` writes `google/<platform>/gemma4_dense.md`, `gemma4_moe.md` and `qwen3_8_27b.md`
for the model families that have runs; `eval.tool` writes `google/lcb/<platform>.md` and
`google/gpqa/<platform>.md`. The files hold a generated provenance line (platform, build ids,
dates, run count) and the tables, nothing else; everything a reader needs beyond the numbers
is in this file.

**Selection.** Every run under the given roots is read. A run is valid when its process
exited 0, it ran every iteration its `meta.json` asks for, and (LiteRT) its log shows the
NVIDIA dispatch executing a fully delegated graph (the CLI can exit 0 after falling back to
the CPU). Each table cell shows the newest valid run of its kind, by start time; older runs
stay in the cache and are not shown. The kinds, from a run's meta: synthetic latency, memory
(with the model file mapped, and without mmap for llama.cpp's host-memory column), real-text
plain and MTP latency, cold start, answer check. `--sources FILE` writes the run behind every
cell.

## What the tables show

**Workloads** (`workloads.json`, bench.sh's presets) are named by their context capacity. Each
prefills the capacity less 1,024 tokens and decodes 256: 2k (`short`) = 1,024 prefill tokens at
2,048 capacity; 4k = 3,072 / 4,096; 8k = 7,168 / 8,192; 16k = 15,360 / 16,384; 32k = 31,744 /
32,768; 64k = 64,512 / 65,536; 128k = 130,048 / 131,072; 256k = 261,120 / 262,144 (`30k`,
30,720 / 31,744, is the earlier top workload, kept for `ci.sh`). The 12B and Qwen 3.8 27B add
128k; the 26B adds 4k and 64k (its litert-community export holds 64k as exported), and its 128k
and 256k are real-text runs with context expansion of the export and a 5,120 / 10,240 MiB
device reserve for the experts. Where a workload has a real-text run, the decode and prefill tables show it
(both runtimes prefill the same tokens there: LiteRT-LM's synthetic prompt is one sentence
padded with token 0, llama-bench's is its own, and a mixture-of-experts model routes the two
differently); the synthetic run fills a workload without one. A run of another definition of
its workload (context, decode length, prefill or prompt) is not a cell.
MTP is measured at 128k and 256k only where the platform's memory holds it (`platforms.json`'s
`long_context_mtp`: the RTX Spark, not the 16 GB RTX 5080). llama-bench sizes its own
capacity per phase (prompt + generation + depth, rounded up), so the memory comparison
includes different KV capacities.

**Decode and prefill speed** are the CLI's own rates (`Decode Speed`, `Prefill Speed`) over the
measured iterations: 8 iterations with 2 discarded at 1k, 4 with 1 discarded above, because
TensorRT-RTX captures an engine's CUDA graph at its second execution and a 1k prompt is one
prefill chunk per iteration. llama.cpp's columns are llama-bench's means (`-p N -n 0` for
prefill, `-p 0 -n T -d N` for decode at that depth), without the warm-up repetitions a run's meta
declares: llama-bench's first repetition is cold (on Windows a 12B 1k prefill reads 1,235 tokens/s
against 5,865 after it). The speedup is TensorRT-RTX over llama.cpp.

**MTP** rows use real text (the prompt files of LiteRT's benchmark: `prompt_1k`, `_3k`, `_7k`,
`_15k`, `_31k`, `_63k`, `_127k` and `_255k`, a prefix of one body of documentation and then a question, cut so
that the prompt in the model's chat template is exactly the workload's prefill) with stop tokens
honored: three
conversations with one discarded for plain decoding, four with two discarded under speculative
decoding (the decode engine's capture falls in the second conversation). At the 26B's 128k and
256k (the 255k prompt is SKILL.md's, built from the 128k document), on a `long_context_mtp`
platform, TensorRT-RTX's plain figure is the long-context run of the decode table (four
conversations, one discarded) and its MTP run adds the drafter to that run's context
expansion and device reserve; llama.cpp's server runs both as at the other workloads. A model
file without an MTP drafter (the 26B's vision export) has no MTP cells. Acceptance is
accepted drafted tokens over drafted tokens; it measures agreement, not correctness. E2B and
E4B sample greedily; 12B, 26B and Qwen use top-k 64, top-p 0.95, temperature 1.0 (their
files' policy); llama-server's completions use the same sampler with seeds 1, 2, ... in the
template LiteRT-LM renders (one user turn, then the model turn with the empty thought channel
that turns thinking off), so the "prefill tokens" column is the same in both runtimes.

**Memory** is the device-wide `nvidia-smi memory.used` peak of a dedicated one-iteration run,
desktop allocations included, and the process's peak host memory: GNU time's peak RSS on
Linux (file mappings counted), the peak working set on Windows. llama.cpp's host figure comes
from a run without mmap (`-lm none`); its GPU peak from the mapped run where there is one. The
26B's llama.cpp runs use `-lm none` and 512-token physical batches; the dense models 1,024.
Long-context 26B runs on TensorRT-RTX place expert weights in mapped host memory.

**Start-up** comes from the cold run (a fresh AOT, runtime and CUDA cache pool: the compiler
phase, the engine builds, the executor's init and the whole process) and from the 1k
synthetic latency process as the warm start (its whole-process time includes its
iterations). Model files are read into the OS file cache before a model's group, so neither
is a cold disk read. **Answer check**: the CLI's Paris question on the NPU and on the CPU, with 16
output tokens, or the `verify_output_tokens` of a model that reasons before it answers (Qwen 3.8
27B: 256).

**llama.cpp models and settings** (`models.json`'s `llama` entries): E2B and E4B are Google's
mobile-QAT checkpoints, the quantization of their LiteRT exports, as Unsloth's `UD-Q2_K_XL`
GGUFs repacked from TQ2_0 to Q2_0 (`llama/repack_mobile_qat.tool`; v0.8.0's CUDA backend has
no TQ2_0 kernels and would compute those tensors on the CPU); 12B and 26B are Unsloth's QAT
`UD-Q4_K_XL` GGUFs; Qwen 3.8 27B is `Q4_0`; each with its Q8_0 MTP drafter GGUF. A run of
another file is not a cell: the E2B/E4B llama.cpp cells of `5080` and `5080_wsl` stay empty
until those machines measure the mobile-QAT files (`rtx_spark`'s rows are them). Settings
everywhere: `-fa on -ngl 99 -t 20 -b 2048`, `-ncmoe 0` for the 26B (not passed at its 128k and
256k on native Windows, where llama.cpp places the MoE experts itself; `LLAMA_NCMOE` sets it),
`--spec-type draft-mtp
--spec-draft-n-max 3 -ngld 99` under MTP. A GGUF and a LiteRT export are different files even at
the same quantization recipe; speed ratios do not establish equal accuracy.

**Platform notes.** On native Windows the figures include the desktop's GPU use; the 5080's
Smart App Control blocked freshly built unsigned DLLs until it was turned off (2026-11-03);
"CUDA - Sysmem Fallback Policy" is at its driver default (the runner marks a llama.cpp run
whose process sits within 1 GiB of the device with 0.5 GiB shared). The RTX Spark is a laptop
whose GPU is power-capped under sustained load (clocks fall from about 2.4 to 1.65–1.8 GHz),
so sustained rates sit below first-iteration ones; one LiteRT process launched from an SSH
session there failed once with `0xC0000142` and succeeded on repeat. The WSL tables
(`5080_wsl`) were measured on a host whose monotonic clock ran 1–5% fast between 2026-10-20
and 2026-10-28 (the kernel tick above 10,000 µs): their tokens/s read low by that much.
`clock_check.tool` (`python3 clock_check.tool 3` prints the state) records the host's clocks with
every Linux run and refuses an unfit one for a formal run; the Windows runners do not call it.

## Evaluate

**LiveCodeBench v6** (`eval/lcb`): `fetch.sh` downloads release v6's 175 problems, `select.tool
--all` writes `selection.json` (tracked), the prompts and the decoded tests; `run.sh MODEL
plain|mtp [MAX_TOKENS] [LABEL]` generates one answer per problem through LiteRT-LM on
TensorRT-RTX (`run_llama.sh` through llama-server), `grade.tool RUN_DIR` runs each answer's
tests the way LiveCodeBench does and writes `grades.json`. Runs live under
`$EVAL_RUNS` (default `$LITERT_BENCH_ROOT/eval/lcb/runs`). One question, predictably:

```sh
eval/lcb/question.sh 26b plain 139          # the 139th problem of selection.json
eval/lcb/question.sh 26b mtp abc397_a 30720 # by id, with a 30,720-token output limit
```

`report/eval.tool` shows, per model, runtime, mode, output limit and sampler, the newest run
that answered every selected problem: passed / attempted (a problem passes when every test
passes), answers without code, decode speed, output length and draft acceptance, and the
per-problem verdicts.

**GPQA Diamond** (`eval/gpqa`): `fetch.sh` downloads the authors' release (keep the questions
out of logs and commits); `run.tool --model qwen27b --label L [--count 10 | --question ID|N]`
runs each question through the platform's bench runner by Artificial Analysis's published
method (its four-option prompt, its answer regexes with the last match taken, zero-shot
pass@1, temperature 0.6 with top-k 20 / top-p 0.95 and a fixed seed per question, up to
32,768 output tokens), scoring against the dataset's answer key. A 32k reasoning answer takes
about 40 minutes at 13 tokens/s; LiteRT-LM's default 10-minute session wait must be raised for
such runs.

**One process, several engines** (Linux). `EVAL_ONE_PROCESS=1` (`run.sh`) or `--one-process`
(`gpqa/run.tool`) loads the model once and runs every problem in one process
(`eval/one_process.sh`, `eval/engine_runner.tool`, LiteRT-LM's C API through its Python package
named by `LITERT_LM_PYTHON`), each problem in a fresh conversation configured as the CLI's, the
answers the CLI's. `EVAL_ENGINES=N` / `--engines N` decodes N problems side by side, an engine
each, the weights held once; `EVAL_BATCH=1` (or `--env LITERT_NVIDIA_DISPATCH_SLOTS=N`) runs
their concurrent decode and MTP verify steps as batched launches, each answer the same as alone.
`EVAL_ORDER_FROM` / `--order-from` takes the problems longest first by an earlier run's lengths,
so that several engines do not end on one long answer.

**One process, one loaded model, several sequences** (Linux; plain decoding). `EVAL_SLOTS=N`
(`run.sh`, with `EVAL_ONE_PROCESS=1`) or `--slots N` (`gpqa/run.tool --one-process`), N from 1
to 8, decodes N problems side by side as the sequences of one loaded model: LiteRT-LM's
continuous batching on the NVIDIA executor. It sets `LITERT_NVIDIA_EXECUTOR_SLOTS=N` and, for 2
slots and more, `LITERT_NVIDIA_DISPATCH_SLOTS=N` (the batched decode engines of 2 to N slots are
compiled beside the decode engine, as for `EVAL_BATCH=1`; 1 slot has none and runs without that
variable), and puts `"slots": N` in the job
list, which `engine_runner.tool` writes into its summary. The runner still makes N engines, each
on a thread of its own, taking the next problem when it is done with one; with the executor's
variable set they are handles of one model load, each holding one slot (its caches, its
position, its sampler), and the decode steps of the slots that are ready run as one launch.
`EVAL_ENGINES=M` / `--engines M` (1 to N) makes fewer handles than slots. Not with `EVAL_BATCH`
(several engines whose steps meet in the dispatch) and not with `mtp`. With `EVAL_SLOTS` /
`--slots`, `LITERT_NVIDIA_EXECUTOR_SLOTS` never goes in `EVAL_ENV` / `--env`; for N of 2 and
more, `LITERT_NVIDIA_DISPATCH_SLOTS=v` is accepted in `EVAL_ENV` / `--env` (and in
`engine_runner.tool`'s environment) when N <= v <= 8 — so a run with fewer slots can reuse a pool
compiled for more, since the variable's value is in the AOT key — and refused otherwise; for N = 1
it is refused (one handle on the slots build is `EVAL_SLOTS=v EVAL_ENGINES=1`). The scripts check
this before writing anything, and `run.json` records the effective value. A problem's files are
those of `EVAL_ENGINES`. Without `EVAL_SLOTS` / `--slots` the scripts do what they did before it:
for N of 2 and more,
`EVAL_ONE_PROCESS=1 EVAL_ENGINES=N EVAL_BATCH=1 EVAL_ENV="LITERT_NVIDIA_EXECUTOR_SLOTS=N"`
(`gpqa/run.tool --one-process --engines N --env LITERT_NVIDIA_DISPATCH_SLOTS=N --env
LITERT_NVIDIA_EXECUTOR_SLOTS=N`) is the same run through the scripts as they were.

A sequence's decode steps run in the decode engine when it steps alone and in the batched engine
of n slots when n sequences step together, n changing as sequences start and end. Each slot
computes what the decode engine computes for that slot's buffers, bit for bit, as long as
TensorRT-RTX picks the same kernels for a layer in every one of those engines
(`compiler/slot_network.h`); nothing guarantees that it does. On an RTX 4090 (18 LiveCodeBench
problems, context 10,240): `EVAL_SLOTS=1` is byte-equal (18/18) to the default 1-engine run, and
`EVAL_SLOTS=N EVAL_ENGINES=1` is byte-equal (18/18) to the 1-engine slots-build run
(`LITERT_NVIDIA_DISPATCH_SLOTS=N`), on all three public Gemma 4 profiles (`e2b`, `e4b`, `26b`).
With multiple active slots, `26b` (N=4) is byte-equal (18/18) to the 1-engine slots-build run and
across repeats. On `e2b` and `e4b` (N=8), native TensorRT/Myelin subgraphs cloned per slot pick
different kernels across slot counts, so the batched engines round differently and answers diverge
from the 1-engine run after the first tokens (as with `EVAL_BATCH=1`; on the 18-problem LCB sample
pass counts were 6–7/18 vs 8/18 on `e2b` and 11/18 vs 7–9/18 on `e4b`). Compare a run's `.out`
files with those of one engine before relying on exact-answer parity on a device and model.

The first run of a pool with N slots (or with `EVAL_BATCH=1` and N engines) compiles the batched
decode engines of 2 to N slots, on the CPU, before the first problem starts: on an RTX 4090 host
the cold compile took ~1,915 s for `e2b` (N=8; next load 5.6 s), ~2,116 s for `e4b` (N=8), and
~55 s for `26b` (N=4). With `LITERT_NVIDIA_DISPATCH_SLOTS` set the compiler also lowers the decode
step itself differently (declining fusions that have no batched twin), so the decode engine of such
a pool is not the one of a pool compiled without it. On the RTX 4090, `e4b` (N=8) and `26b` (N=4)
run with CUDA graphs (0 capture failures) and beat both `EVAL_ENGINES` and `EVAL_BATCH=1` at lower
peak GPU memory. On `e2b` (N=8) at context 10,240, the compiler skips the CUDA INT8 attention
plugin for single-KV-head caches (`kSingleHeadNativeCacheLimit`), cloning native cuDNN attention
subgraphs whose whole-graph capture fails and recovers without CUDA graphs; `e2b` at N=8 uses less
memory than `EVAL_ENGINES=8` and is faster than 1 engine, but slower than `EVAL_ENGINES=8` and
`EVAL_BATCH=1`.

LiteRT-LM of 2026-11-20 or later (d7ed592) sets LiteRT's compiler plugin directory only when it
is asked to (`--litert_compiler_lib_dir`); without it the model is not compiled for the backend
and runs on the CPU, with no error (E2B decodes at 15-20 tokens/s, the 26B near 1). The CLI
runners (`bench.sh`, `windows/bench.tool`, `eval/lcb/run.sh`, `teacher_forced.sh`, nvguard) pass
the flag when the CLI binary knows it, so both older and newer CLIs work (`nb_cli_lib_args` in
`env.sh`). LiteRT-LM's C API has no setter for that directory at 097bd757, so the one-process
runner, which goes through the C API, cannot reach the backend with such a LiteRT-LM until it
has one: `engine_runner.tool` calls `litert_lm_engine_settings_set_litert_compiler_lib_dir` when
the library exports it.

The Windows path needs, and does not have yet: (1) LiteRT-LM's C API library built as a DLL with
MSVC (at LiteRT-LM 42531a01 `c/engine.cc` puts an `#if` inside `LITERT_LM_C_ASSIGN_OR_RETURN`'s
arguments, which MSVC rejects; a 12-line fix hoists the `ScopedFile` into a variable first, not
applied, as LiteRT-LM is not changed here), and the `litert_lm` Python package around it;
(2) the shell steps of `one_process.sh` (it fills in the model, the dispatch library directory
and the cache pool of the job list, sets the pool's environment and runs `engine_runner.tool`) on
`windows/common.tool`'s paths instead of `env.sh`'s, and `run.sh`'s one-process branch without
GNU `time`; `gpqa/run.tool --one-process` refuses to run on Windows until then.

## The merge into LiteRT

The tree maps onto `litert/vendors/nvidia/benchmark/` as it is: `report/`, `windows/`,
`llama/`, `eval/`, `google/`, the three JSON registries and this README join LiteRT's
`env.sh`, `build.sh`, `bench.sh`, `matrix.sh`, `report.py` and `prompts/`. `env.sh` here is
not copied (LiteRT's is the real one), nor is `env.local.sh.example` beyond what LiteRT's
already lists. Ported Python carries the `.tool` suffix; nothing imports it by module name
(the files load each other with `importlib`'s `SourceFileLoader`).

## History

The earlier form of this repository kept processed snapshots, validations, diagnostics and
per-platform runners; they are in its history, last at commit `24fee92`: the WSL record
(`bench/`, `MEASUREMENTS.md`), the Windows 5080 matrix and its diagnostics (`windows_5080/`),
the RTX Spark harness, Qwen report and nvguard check (`rtx_spark/`), the minimal LiteRT-LM
study (`lm_minimal_20261102/`), the LiveCodeBench provenance (`eval/lcb/`), and the importer
that moved the published runs into the caches (`tools/import_legacy.py`). The caches hold
those runs: `~/.local/state/litert-nvidia-benchmark-wl/measured` and `eval/` on cuda-wsl,
`C:\Users\lijin\dev\windows_5080\measured` on the 5080, and
`work\rtx_spark\measured` and `work\rtx_spark\eval` on the RTX Spark.

## Open items

- The 5080's and WSL's E2B/E4B llama.cpp rows against the mobile-QAT files are not measured yet
  (the 5080's earlier mobile-QAT batches are in the retired `windows_5080/runs`, in the old capture
  format). The RTX Spark's Gemma 4 31B attempt (a weights-only export LiteRT cannot run) is a
  record in the history, not a table.
