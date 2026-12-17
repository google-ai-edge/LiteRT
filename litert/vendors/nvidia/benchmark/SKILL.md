---
name: litert-nvidia-benchmark
description: Build and measure Gemma 4 through LiteRT TensorRT-RTX, run its bounded CI suite, and inspect performance and cache evidence.
---

# NVIDIA (TensorRT-RTX) benchmarks of the Gemma 4 models

One measurement is one run of the LiteRT-LM advanced CLI in benchmark mode on the
NVIDIA backend; the CLI's own benchmark report is the data. These scripts build the pieces,
choose the flags of a workload, keep a run's files together and turn run directories into tables.

| File | Role |
|---|---|
| `env.sh` | paths (the LiteRT tree, LiteRT-LM, the SDK, CUDA, the state directory, the model files) and the TensorRT-RTX environment of a model cache pool; an optional `env.local.sh` next to it sets a machine's paths |
| `build.sh` | builds the compiler plugin, the dispatch library and the LiteRT-LM CLI with Bazel into the state directory |
| `bench.sh` | one measurement: `--model e2b\|e4b\|12b\|26b\|FILE --out DIR [--workload short\|8k\|16k\|30k\|32k\|128k\|256k] [--metric latency\|memory\|verify\|cold] [--mtp] [--prompt-file FILE] [--iterations N] [--context N] [--label NAME] [--cli-arg ARG] [--env NAME=VALUE]` |
| `ci.sh` | `ci.sh OUT_DIR`: 12B cold 128k, 12B hot 32k, 26B cold MTP 32k; builds once, validates and prints results |
| `matrix.sh` | the data points of the record: `matrix.sh OUT_DIR [MODEL...]`, `BENCH_GROUPS="context mtp init verify"` selects the groups |
| `report.py` | tables from run directories: `python3 report.py [--json] RUN_DIR...` |
| `teacher_forced.sh` | the decode logits against LiteRT-LM's CPU, fed the same tokens, and their pass bar (`tools/teacher_forced.py gate`): `reference --model M --set DIR` once for a set of prompts, then `run --model M --set DIR --out DIR [--env NAME=VALUE]` per build or setting |
| `prompts/` | the real prompts: `prompt_1k`, `_3k`, `_7k`, `_15k`, `_31k`, `_63k` and `_127k` are a prefix of `prompt_128k`'s documentation (repeated where one copy is too short) and its question, cut to exactly 1,024, 3,072, 7,168, 15,360, 31,744, 64,512 and 130,048 tokens in the model's chat template (the 2k, 4k, 8k, 16k, 32k, 64k and 128k workloads' prefill); `prompt_1024`, `_8k`, `_16k`, `_30k` and `_128k` are the earlier, approximate ones |

## Setup

```
cp env.local.sh.example env.local.sh   # or export the variables below
```

`env.sh` reads, all optional: `LITERT_RT_DIR` (this tree; default the tree the script is in),
`LITERT_LM_DIR` (a LiteRT-LM checkout; default `../../llm/LiteRT-LM` next to the tree),
`TENSORRT_RTX_ROOT` (the SDK; default `~/opt/tensorrt-rtx-sdk`), `CUDA_HOME`
(default `/usr/local/cuda`), `LITERT_BENCH_ROOT` (builds, caches and runs; default
`~/.local/state/litert-nvidia-benchmark-wl`), `LITERT_BENCH_MODELS` (the litertlm files; default
`$LITERT_LM_DIR/../models`), `LITERT_BENCH_DISTDIR` (a Bazel `--distdir` for offline builds).
Put them in `env.local.sh` (sourced first by `env.sh`) or export them before calling a script.

## Bounded CI

Run from this directory after configuring `env.local.sh`:

```sh
./ci.sh "${LITERT_BENCH_ROOT:-$HOME/.local/state/litert-nvidia-benchmark-wl}/runs/ci_$(date -u +%Y%m%dT%H%M%SZ)"
```

Use a fresh output directory. `ci.sh` calls the existing build and benchmark
scripts and prints shell-escaped commands, step elapsed seconds, the report,
and `rg` excerpts of initialization and cache events. It needs Bash, Python 3,
Bazel, GNU time, flock, rg and nvidia-smi, plus the configured models and SDK.
It does not require the measurements repository or modify its reports.

The three checks are 12B cold at 130,048 prompt tokens; 12B hot at 30,720
prompt tokens with three iterations; and 26B cold with MTP on the fixed
`prompts/prompt_30k.txt` (about 30k actual tokens). Workload `30k` has 31,744
context capacity; the `32k` preset is 31,744 synthetic prompt tokens at 32,768
capacity. Every check requests 256 decode tokens. Real-text runs honor stop tokens.

Cold uses a new artifact/runtime/CUDA pool. Model bytes are deliberately
pre-read into the OS page cache. Hot has an explicit preparation invocation
for the same workload and pool, followed by the measured invocation. CI
requires cold compilation and hot AOT hits with no compilation, complete
iterations, populated prefill and decode, total initialization, and MTP
statistics where applicable. There are no timing regression thresholds yet.

Host preparation is external: on cuda-wsl use `zsh -lic benchmark` before a
formal measurement and set `CI_HOST_MODE=formal`. Without formal preparation,
leave the default `CI_HOST_MODE=diagnostic` and label timings accordingly.
The runners refuse competing CUDA compute processes. Every run records the
host's clocks in its `meta.json` (`host_clock`, from `clock_check.tool`: the
kernel tick and frequency, the monotonic clock's rate against the raw clock),
since the CLI's rates are read on the monotonic clock; a formal or
idle-verified run is refused, with the reasons, when the tick is not 10,000 us
or that rate is off by more than 0.1%, and a diagnostic run warns and records.
A refusal is the host's clock to fix (root: the kernel tick, or the
clocksource), not the benchmark's; `python3 clock_check.tool 10` shows the
state. Do not drop global OS
caches or stop unrelated applications. Model-file cache, compiled artifacts,
process warm-up and prompt/KV reuse are distinct states; “hot” describes the
preparation above, not every possible cache combination.

`report.py` prints preparation and measured processes as separate rows, with
whole-process wall time, total initialization, executor time, compiler and
engine generation time, AOT hits/misses, compiled partitions, prefill/decode,
MTP acceptance and memory when sampled. A dash means unavailable; compile and
engine durations overlap initialization and must not be added to it.

## Measuring

```
./build.sh                                     # once per change of the trees (minutes)
./bench.sh --model e4b --out RUNS              # decode and prefill at 2k, the default workload
./bench.sh --model e4b --workload 8k --metric latency --mtp \
    --prompt-file prompts/prompt_8k.txt --iterations 3 --out RUNS   # MTP on real text
./bench.sh --model 26b --metric verify --out RUNS                   # the Paris answer check
python3 report.py RUNS                         # the table of every run under RUNS
BENCH_GROUPS="context mtp" ./matrix.sh RUNS e4b 12b   # the record's data points for two models
```

Each run directory holds the CLI's log and benchmark report (`cli.log`), GNU time's accounting
(`time.txt`), the nvidia-smi samples of a memory run (`gpu.tsv`) and the run's settings
(`meta.json`). Compiled engines, runtime caches and the CUDA JIT cache live in a pool under
`$LITERT_BENCH_ROOT/cache/models/<model>/<build id>`, the build id being the two trees' commits
(a `+` marks local changes), so a changed tree compiles afresh and an unchanged one starts warm.
A pool's TensorRT-RTX environment (`nb_runtime_env` in `env.sh`) is its paths alone: the model
file and the AOT and runtime cache directories. The compiler's and dispatch's defaults are the
settings of every model (the validated LLM partition policy, BF16 activations, the CUDA GEMV
plugins, the shared weight store); `--env NAME=VALUE` overrides one for an experiment, in a pool
of its own (`--pool DIR`).

Use one `LITERT_BENCH_ROOT` for the standalone scripts and any measurement or evaluation
wrapper. Source/build identities already separate model pools; a branch does not need a
separate benchmark root. Put experimental pools under `$LITERT_BENCH_ROOT/cache/models/`
with `--pool`, and use `--metric cold` for a new pool under `cache/scratch/`.

Within the root, `cache/build/` holds Bazel outputs and the runnable binaries;
`cache/models/<model>/<build id>/` holds `aot/`, `runtime/`, `compiler/cuda/`, and `cpu/`
caches. `runs/` holds measurement evidence. Retired model pools and completed scratch
pools can be removed without deleting the corresponding runs; keep pools and build
outputs needed for current work. Model downloads stay in their configured model directories.

## Experimental 26B long context

This requires a LiteRT-LM build with `--allow_context_length_expansion` and
TensorRT-RTX 1.7 weight-store support. Point `LITERT_LM_DIR` at that checkout
before `./build.sh`. Keep the baseline arithmetic settings in `env.sh`.

The 26B export uses context marker 32,771. LiteRT-LM normally limits it to
32,768. The opt-in lets the context dimension grow to `--max_num_tokens`;
prefill and decode batch limits are unchanged. It is only suitable for exports
whose position encoding and constants support the requested length. It does
not establish long-context answer quality.

The existing MoE plugin places whole layers of expert weights in GPU memory
while space remains above `LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB`. Other layers
use pinned, mapped host memory, which GPU kernels read across PCIe. This is a
VRAM reserve at weight-loading time, not a total GPU-memory limit. KV buffers,
activation workspaces and masks still need GPU memory. The default 512 MiB
reserve was chosen for shorter contexts; use an explicit reserve for these
experiments and check the actual allocation and completion logs.

For the 128k workload (131,072 capacity) and its 130,048-token real-text prompt:

```sh
OUT="${LITERT_BENCH_ROOT:-$HOME/.local/state/litert-nvidia-benchmark-wl}/runs/long_context_$(date -u +%Y%m%dT%H%M%SZ)"
./bench.sh --model 26b --workload 128k --metric cold --mtp \
  --prompt-file prompts/prompt_127k.txt --out "$OUT" \
  --cli-arg --allow_context_length_expansion=true \
  --env LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB=5120
```

Generate the 255k prompt from the checked-in documents without storing another
large prompt in Git. With the 26B's tokenizer and chat template this is exactly
261,120 tokens, the 256k workload's prefill; the benchmark report gives the
actual prefill count.

```sh
mkdir -p "$OUT"
python3 - prompts/prompt_128k.txt "$OUT/prompt_255k.txt" <<'PY'
import sys
from pathlib import Path
body, separator, question = Path(sys.argv[1]).read_bytes().decode().rpartition("\n\nQuestion:")
assert separator
Path(sys.argv[2]).write_bytes(("\n\n".join([body] * 3)[:836037].rstrip()
                               + separator + question).encode())
PY
./bench.sh --model 26b --workload 256k --metric cold --mtp \
  --prompt-file "$OUT/prompt_255k.txt" --out "$OUT" \
  --cli-arg --allow_context_length_expansion=true \
  --env LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB=10240
python3 report.py "$OUT"
rg 'Expanding exported context|arenas now|Prefill|Decode|Total init' "$OUT"/*/cli.log
```

The 256k preset has 262,144 total context capacity and requests 256 output
tokens. `--context` overrides capacity and records it in `meta.json`; it does
not override the output budget. Real-text runs honor stop tokens. A successful
check requires a populated long prefix followed by decode and a positive host
arena count. Initialization alone does not validate long-context execution.
Treat timings as diagnostic unless the host passed formal preparation.

## Measurements against llama.cpp, and the tables

[README.md](README.md) is the method and manual of the comparison tables under `google/`
(the RTX 5080 on native Windows and WSL, the RTX Spark): `windows/bench.tool` and
`windows/matrix.tool` are bench.sh and matrix.sh on native Windows (`windows/config.json`
names the machine), `llama/` measures llama.cpp the same way, `eval/` runs LiveCodeBench and
GPQA, and `report/tables.tool` / `report/eval.tool` rewrite `google/` from the machine's
cached runs, the newest valid run per cell. The `.tool` files are Python
(`python3 file.tool`); `test_tables.tool` tests the processing on synthetic runs.
