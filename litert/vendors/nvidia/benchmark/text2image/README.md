# FLUX text2image benchmark

Measures FLUX.2 [klein] 4B and FLUX.3 image klein image generation on one
NVIDIA GPU with three backends that are given the same prompts, seeds and
initial noise:

| Backend | What runs the denoising transformer |
|---|---|
| PyTorch eager | `diffusers` `Flux2KleinPipeline`, bf16 |
| `torch-tensorrt-rtx` | A TensorRT-RTX engine compiled by NVIDIA's `demo/flux2` code |
| LiteRT | LiteRT's NVIDIA (TensorRT-RTX) backend, driven through `omni_runner` |

Linux only. Nothing is downloaded at run time: every model, latent file and
external source directory is passed as a path.

## Running the files

Every import between files of this folder is absolute from the root of the
source tree. Run the files with a Python interpreter on the lab machine, from
a copy of this folder that keeps its path from that root. Set `PYTHONPATH` to
the directory that holds the top-level package of the imports. No
`__init__.py` files are needed (namespace packages).

```
R=~/odml/flux                 # root on the lab machine
PKG=litert/vendors/nvidia/benchmark/text2image
mkdir -p "$R/bench/$(dirname $PKG)"
cp -r <source tree>/$PKG "$R/bench/$PKG"
T2I=$R/bench/$PKG
export PYTHONPATH=$R/bench
PY=$R/venv_ga/bin/python
$PY $T2I/make_latents.py --verify --out_dir $R/latents
```

The lab environment has no absl, so the scripts use `argparse`, `logging` and
`unittest`.

## Files

| File | Purpose |
|---|---|
| `prompts.txt` | The 8 prompts. Byte-exact; do not edit. |
| `t2i_protocol.py` | Prompts, image schedule, `.npy` header reader and writer, latent manifest, configuration id. Standard library only. |
| `make_latents.py` | Writes and verifies the initial latent files and the pattern files. |
| `t2i_timing.py` | Phase recorder, per-image timing, statistics, protocol checks. Standard library only. |
| `t2i_vram.py` | `nvidia-smi` sampler, GPU queries, VRAM summary. Standard library only. |
| `t2i_result.py` | Result schema and validation, atomic write, run directory and cache directory rules, exit codes. Standard library only. |
| `t2i_run.py` | Steps every driver performs the same way: input checks, GPU snapshot and warnings, closing the VRAM sampler, writing the result. Standard library only. |
| `bench_torch.py` | PyTorch side: `eager`, `eager_fp8` (FLUX.3), `trt_demo` (FLUX.2), `trt_fp16`. |
| `bench_litert.py` | LiteRT side: drives `omni_runner` and records what it reports. |
| `compare_images.py` | PSNR and SSIM between the images of two runs, contact sheets. NumPy and Pillow. |
| `report.py` | Markdown report and number ledger from run directories and compare files. Standard library only. |
| `report_ledger.json` | Hill-climb ledger read by `report.py --hillclimb_ledger`: the Round-1 PyTorch eager references and Drop #4 rows, and the drops recorded since. |
| `env_report.py` | Says whether a Python environment can run the PyTorch side: one probe per requirement, each in its own child interpreter. Standard library only; imports nothing from this folder. |
| `requirements_ga.txt` | Pinned package versions of the `ga` environment (Linux x86_64, CPython 3.12, CUDA 12, driver 550.x). |
| `requirements_f3.txt` | The `ga` environment plus `torchvision==0.29.1+cu126` (required by FLUX.3's tokenizer class). |
| `setup_env.sh` | Creates or updates a virtual environment offline from a wheelhouse, writes `bin/t2i_python` and runs `env_report.py`. |
| `t2i_testing.py`, `testdata/` | Test helpers and fake programs (`fake_nvidia_smi.py`, `fake_omni_runner.py`, `fake_python.py`). |

## Protocol

Batch 1, 4 steps, no guidance (`guidance_scale=1.0`; the model is
step-distilled).

| Name | Image | `max_sequence_length` | Token grid | Image tokens |
|---|---|---|---|---|
| R256 | 256x256 | 256 | 16x16 | 256 |
| R512 | 512x512 | 512 | 32x32 | 1024 |
| R1024 | 1024x1024 | 512 | 64x64 | 4096 |

One process generates `W + N` images in a row. Image `i` uses

-   seed `i`,
-   prompt `i mod 8` (zero-based line of `prompts.txt`),
-   slice `i` of the latent file of its resolution.

A formal run has `W = 2` warm-up images (`i = 0, 1`), whose timings are
excluded from every statistic, and `N >= 10` timed images.

### `prompts.txt`

8 lines, LF line endings, a final newline, characters from `[A-Za-z ,.-]`
only (safe in TSV, JSON and shell). sha256
`7f710af807ae6162511b18a1dd16da370cd3d5a92f21d42ad0f4188328e3181d`. Line 2
(zero-based) is the prompt with text to render.

### Initial latent files

One file per resolution, NumPy `.npy` format 1.0, `'<f4'`, C order, shape
`(K, 128, H/16, W/16)`, `K = 16`:

| File | Shape | Data bytes |
|---|---|---|
| `init_latents_h256_w256_k16.npy` | `(16, 128, 16, 16)` | 2097152 |
| `init_latents_h512_w512_k16.npy` | `(16, 128, 32, 32)` | 8388608 |
| `init_latents_h1024_w1024_k16.npy` | `(16, 128, 64, 64)` | 33554432 |

Slice `x[k:k+1]` is the tensor `Flux2KleinPipeline.__call__` accepts as
`latents=`: plain `N(0, 1)` noise before packing, channel
`p = c*4 + ph*2 + pw` for VAE channel `c` and position `(ph, pw)` in the 2x2
patch. Slice `k` is drawn as

```python
torch.randn((1, 128, H // 16, W // 16),
            generator=torch.Generator('cpu').manual_seed(k),
            dtype=torch.float32)
```

with one fresh generator per slice. The benchmark drivers require
`W + N <= K`, so they never wrap around.

A runtime that keeps the latent token-major, `[tokens, 128]` with token
`t = i*Wg + j`, loads slice `k` as

```
lat[(i*Wg + j)*128 + p] = data[k][p*Hg*Wg + i*Wg + j]
```

which in NumPy is `x[k].reshape(128, Hg*Wg).transpose(1, 0)`.

`latents_manifest.json` in the same directory lists every file with its shape
and sha256. The files are distributed as bytes: a consumer either uses the
distributed file or reproduces its sha256.

### Pattern files

`pattern_h{H}_w{W}_k16.npy` has the same header and shape and holds
`x[k, p, i, j] = k*524288 + p*4096 + i*64 + j` (exact in float32). After a
correct load of slice `k` into the token-major layout,
`lat[(i*Wg + j)*128 + p] == k*524288 + p*4096 + i*64 + j`. It tests a loader
without any random number generator.

## Timing

One image has three phases. At every border the GPU is synchronised before the
clock is read.

| Border | Where |
|---|---|
| `t0` | just before the pipeline is called |
| `t1` | first call of the denoising transformer for the image |
| `s_i` | end of denoising step `i` |
| `t_end` | just after the pipeline returned |

`text_encode_ms = t1 - t0` (tokenising, text encoder, latent and timestep
preparation), `denoise_step_ms[i]` is one transformer call plus scheduler
step, `vae_decode_ms = t_end - s_last`, and `total_ms` is their sum.
Converting the output to an 8-bit image (`postprocess_ms`) and writing the PNG
(`png_ms`) are measured separately and are not part of `total_ms`.

Statistics use the timed images only. `denoise_step_ms` in a summary is the
statistic over images of each image's mean step time.

A run is *formal* if it has at least 2 warm-up and 10 timed images, 4 steps,
batch 1, VRAM sampled at 5 Hz or faster, and no degenerate image. Anything
else is recorded with its violations (`NUM_WARMUP_LT_2`, `NUM_TIMED_LT_10`,
`STEPS_NOT_4`, `BATCH_NOT_1`, `VRAM_RATE_LT_5HZ`, `VRAM_UNAVAILABLE`,
`DEGENERATE_IMAGE`) and kept out of headline tables.

## VRAM

Two long-lived `nvidia-smi` children are read on threads for the whole run
(default interval 100 ms), so the method is the same for every backend:

-   device stream, `--query-gpu=timestamp,memory.used,utilization.gpu -lms`;
-   process stream, `--query-compute-apps=timestamp,pid,used_memory -lms`.

Peak VRAM (`peak_minus_idle_mib`) is the highest `memory.used` of the device
stream during the run minus the median it reported before the run loaded
anything (the idle baseline). Right after another run has exited, the first
samples still show that run's utilization and memory, so the baseline starts
only when 10 samples in a row are at or below 10 % utilization; the samples
before that have the phase `settle` and count for nothing. If the GPU does
not settle within 30 s, the last 10 samples are the baseline and the run gets
`GPU_BUSY_AT_START`. On a shared GPU that figure also contains whatever other jobs
allocate or free meanwhile, so the process stream is recorded next to it:
`process_peak_mib` is the highest memory of the benchmark's own process (or
the runner child), and `others_min_mib` / `others_max_mib` show how much the
other processes moved.

Samples are placed between the phases by the timestamp `nvidia-smi` prints,
not by the time the line was read: while TensorRT compiles, the reading
thread is held up for seconds although `nvidia-smi` keeps sampling.
`achieved_hz` and `max_gap_ms` are on that clock too, `max_recv_gap_ms` is
the longest time between two lines being read, and `vram.clock` says
`nvidia-smi`, or `receive` if a timestamp could not be parsed and receive
times had to be used.

`vram_samples.csv` holds every device sample with its phase (`settle`, `idle`,
`init`, `generate`, `after`); `vram_process_samples.csv` holds every process
sample.
If `nvidia-smi` is missing or dies the run continues and records
`method: "unavailable"`; if only the process stream gives nothing, the
process fields are `null`.

## Result files

Every run writes one run directory, for failed runs too:

```
<out_dir>/result.json  run.log  console.log  vram_samples.csv
          vram_process_samples.csv  images/img_000.png ...
          attempts/attempt_001/...
          runner_stdout.log  runner_stderr.log  runner_argv.json   (bench_litert.py only)
```

`console.log` is everything the process wrote to stdout and stderr, including
what native libraries print directly to the file descriptors.

`result.json` has the schema `t2i-bench-result/1` with the sections `schema`,
`status` (`ok` or `failed`), `error`, `run`, `config`, `inputs`, `software`,
`gpu`, `init`, `images`, `summary`, `vram`, `cache` and `warnings`. Every key
is always present; a value that does not apply is `null`. `summary` must equal
the statistics recomputed from `images`. `software.bench_files` holds the
sha256 of every `.py` file of this folder and of `prompts.txt` as they were
when the run was made, so that results of different copies of the benchmark
can be told apart; the report prints a short id of it per row. Results of the
first device runs lack `software.bench_files`, `vram.clock` and
`vram.max_recv_gap_ms` and are still accepted.

-   A run directory that already holds a successful result of the same
    configuration and inputs is reported as `ALREADY_COMPLETE` and left alone.
-   One that holds a successful result of another configuration or other
    inputs is refused, unless `--force` is given.
-   The files of a failed or interrupted attempt are moved to
    `attempts/attempt_NNN/`; nothing is deleted.
-   A cache directory is emptied only if this benchmark created it (it holds a
    `.t2i_cache` marker). The marker names the configuration that owns the
    cache, and a warm run refuses the cache of another configuration, so a
    warm number never comes from another environment's cache.

Exit status of the benchmark drivers: 0 success, 1 internal error, 2 usage
error, 3 preflight failure, 4 backend init failure, 5 failure while
generating.

## `bench_torch.py`

Generates the images of one configuration with diffusers'
`Flux2KleinPipeline` in one process and writes a run directory.

| Mode | Transformer weights | Transformer execution | Text encoder, VAE |
|---|---|---|---|
| `eager` | original `FLUX.2-klein-4B`, bf16 | PyTorch eager, bf16 | PyTorch eager, bf16 |
| `trt_demo` | `FLUX.2-klein-4b-fp8` checkpoint, quantized with ModelOpt at export | TensorRT-RTX engine built by NVIDIA's `demo/flux2` code: FP8 for the quantized linears, other operations bf16 | PyTorch eager, bf16, original weights |
| `trt_fp16` | original, bf16 | TensorRT-RTX engine from the same compile path without quantizers; 16-bit float (the dtype is recorded in the result) | PyTorch eager, bf16 |

Only the transformer is compiled in the `trt_*` modes; text encoder, scheduler
and VAE stay in PyTorch, as in NVIDIA's demo.

There is no `eager_fp8` mode for FLUX.2. PyTorch can run FP8 matrix
multiplications (`torch._scaled_mm`), and diffusers uses it for Black Forest
Labs' `fp8r` checkpoints (per-row weight scales). The FLUX.2 klein FP8
checkpoint is in another layout (one weight scale per tensor and a static
`input_scale`), which that loader does not accept, and Black Forest Labs'
FLUX.2 code has no FP8 path for the transformer. An eager FP8 run of FLUX.2
would therefore measure a layer written for this benchmark, not a maintained
path.

NVIDIA's `flux2_pipeline.py` is loaded from `--nv_demo_dir` at run time; no
NVIDIA code is in this folder. The file must be the pinned version (sha256
`12ec2e5fabef207bcff847aeab04ce38e48966bd16dc8ff21c81485db7ff2de7`,
TensorRT-RTX commit `cbffacf00c7d681bb31793e5413463e836af10d3`) unless
`--allow_unpinned_nv_demo` is given. Deviations from NVIDIA's demo:

-   D1: model files come from local paths (`_download` replaced on the
    instance); nothing is downloaded.
-   D2: images are generated by calling `nv.pipe(...)` with `latents=` instead
    of `nv.infer()`, which draws CUDA-generator noise and has no `latents=`
    argument. Keyword arguments are otherwise those of `infer()`.
-   D3: `output_type="pt"`; the PIL conversion is timed separately.
-   D4: only for `max_sequence_length != 512`: the pipeline call defaults to
    that length during `compile_transformer`.
-   D5: at teardown, after all measurements, the runtime cache is detached
    with NVIDIA's `configure_runtime_cache(..., None)` so that it is written
    before the process ends.

TensorRT-RTX writes its runtime cache (`<cache_dir>/nv/runtime.cache`) when
the engine is released, so the script releases the pipeline before it lists
the cache directory. On the lab GPU one mode kept its engine alive until the
interpreter exited and the file appeared only after the run had listed the
directory; hence D5, which makes torch-tensorrt write the cache without
waiting for the release. If the file is still missing afterwards, `run.log`
names what still refers to the engine modules. A cold run that ends without that file gets the warning
`RUNTIME_CACHE_NOT_SAVED`, and a warm run without it is refused (exit 3): a
warm number is never produced from a cache that was not written.

In the `trt_*` modes the run fails at init (exit 4) unless the pipeline's
transformer is NVIDIA's compiled wrapper and holds at least one TensorRT
engine module, so a row labelled torch-tensorrt-rtx is never measured on a
transformer that silently stayed in PyTorch. The count is recorded as
`init.trt_engine_modules`.

```
bench_torch.py --mode {eager,eager_fp8,trt_demo,trt_fp16}
  --hf_home DIR | --model_dir DIR [--fp8_checkpoint FILE]
  --latents_dir DIR | --latents_file FILE
  --out_dir DIR --height H --width W --max_sequence_length {80,256,512}
  [--nv_demo_dir DIR --cache_dir DIR --cache_state {cold,warm}]   trt modes
  [--model {flux2-klein-4b,flux3-image-klein}]
  [--num_warmup 2] [--num_timed 10] [--steps N] [--env_name NAME]
  [--variant LABEL] [--engine_cache {off,on}] [--runtime_cache {on,off}]
  [--weight_streaming_budget F] [--prompts FILE] [--gpu_index 0]
  [--vram_interval_ms 100] [--strict_gpu_idle] [--allow_unpinned_nv_demo]
  [--force] [--dry_run] [--no_capture_console]
```

-   Nothing is downloaded. `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` are
    set before any Hugging Face import. With `--hf_home` the script finds the
    snapshot directories of the two repositories itself (hub-cache layout,
    revision from `refs/main`); `--model_dir` and `--fp8_checkpoint` override
    it.
-   `--dry_run` checks every input and prints the resolved plan as JSON
    without importing torch and without creating anything.
-   Run directory name: `<out_dir>` is yours to choose; the configuration id
    in the result is
    `torch-<mode>[-<variant>]-<model>-<H>x<W>-t<L>-<env>-<cache state>`.
-   `--cache_dir` is the cache directory of one configuration, shared by its
    cold and warm runs and by nothing else. The temporary directory (`TMPDIR`)
    and `CUDA_CACHE_PATH` of the process are moved below it, because
    torch-tensorrt keeps default caches in the temporary directory.
-   When run as a program, stdout and stderr go to `<out_dir>/console.log`
    once the run directory exists, and the last line on the real stdout is
    `RESULT <result.json> status=<ok|failed> exit=<status>`.
-   Warnings recorded in the result: `GPU_SHARED` (another compute process on
    the GPU at start; informational), `GPU_BUSY_AT_START` (the GPU did not
    settle at or below 10 % utilization within 30 s before the run loaded
    anything; fatal with `--strict_gpu_idle`),
    `GPU_SHARED_MEMORY_CHANGED` (other processes moved by more than 64 MiB,
    so `peak_minus_idle_mib` is not this run's memory alone; use
    `process_peak_mib`), `RUNTIME_CACHE_NOT_SAVED`,
    `FINALIZE_STEP_FAILED:<step>` (a teardown step raised; the result is
    still complete), `NV_DEMO_UNPINNED`, `PROMPTS_NOT_CANONICAL`,
    `LATENTS_MANIFEST_MISSING`.

On the lab machine (layout as in "Running the files"):

```
# First image, eager, 256x256.
$PY $T2I/bench_torch.py --mode eager --hf_home $R/hf_home \
  --latents_dir $R/flux_latents --out_dir $R/runs/smoke-eager-256 \
  --height 256 --width 256 --max_sequence_length 256 \
  --num_warmup 0 --num_timed 1 --env_name ga

# Formal runs of one configuration: cold, then warm, same --cache_dir.
for state in cold warm; do
  $PY $T2I/bench_torch.py --mode trt_demo --hf_home $R/hf_home \
    --nv_demo_dir $R/src/TensorRT-RTX/demo/flux2 \
    --latents_dir $R/flux_latents \
    --cache_dir $R/cache/torch-trt_demo-1024-ga --cache_state $state \
    --out_dir $R/runs/torch-trt_demo-1024-ga-$state \
    --height 1024 --width 1024 --max_sequence_length 512 --env_name ga
done
```

For the environments built on an SDK directory (`ea`, `ga17`) prefix every
command with `LD_LIBRARY_PATH=<SDK>/lib:$LD_LIBRARY_PATH`. The result records
which GPU libraries the process really loaded (`software.loaded_libs`).

## FLUX.3 image klein

| Item | Value |
|---|---|
| `--model` | `flux3-image-klein` |
| Steps | 16 (formal; any other count yields `STEPS_NOT_16`) |
| Guidance | none; `config.guidance_scale` is `null` |
| Text window | 80 tokens (`--max_sequence_length 80`), checked on every image |
| Prompt upsampler | removed |
| Scheduler | `FlowMatchEulerDiscreteScheduler`, shift 6.93 |
| Dtypes | text encoder bf16, transformer bf16 (or `fp8r`), VAE bf16 |
| Initial latents | the same `init_latents_h{H}_w{W}_k16.npy` files as FLUX.2, passed as `latents=` |
| Images, prompts, seeds | image `i` = seed `i` = slice `i`, prompt `i mod 8`, 2 warm-up + 10 timed |
| Resolutions | 256, 512, 1024, square |
| Environment | `venv_f3` = `requirements_f3.txt` (`venv_ga` + `torchvision==0.29.1+cu126`, needed by the tokenizer class) |
| Model files | `--model_dir <dir>` with `modular_model_index.json`, `text_encoder/`, `transformer/`, `vae/`, and for `eager_fp8` `variants/fp8r/model.safetensors` |

Modes of `bench_torch.py` for FLUX.3:

| Mode | Transformer | Notes |
|---|---|---|
| `eager` | bf16, PyTorch | baseline |
| `eager_fp8` | BFL `fp8r` checkpoint, PyTorch, `torch._scaled_mm` | FLUX.3 only; loaded with `BFLQuantizationConfig` and `config=<model_dir>/transformer` |
| `trt_fp16` | bf16, TensorRT-RTX engine built by the benchmark itself | text encoder and VAE on the CPU while the engine is built, on the GPU for every image |
| `trt_demo` | not available | usage error: NVIDIA's demo has no FLUX.3 path |

Differences of FLUX.3 `trt_fp16` from the FLUX.2 `trt_fp16` rows:

-   E1: the engine is built by the benchmark's own function, with NVIDIA's
    compile options, cache helpers and wrappers; NVIDIA's demo class is not
    used, because it supports FLUX.2 only.
-   E2: text encoder and VAE are on the CPU during export and compile. They are
    on the GPU for the JIT run and for every image.
-   E3: the export does not run inside ModelOpt's export mode; the model has no
    quantizers.

Environment note: FLUX.3's tokenizer class imports `torchvision`, so install
`requirements_f3.txt` (`venv_f3`) rather than `requirements_ga.txt`.

```
PY=$R/venv_f3/bin/python

# eager
$PY $T2I/bench_torch.py --model flux3-image-klein --mode eager \
  --model_dir $R/models/flux-3-image-klein --latents_dir $R/flux_latents \
  --out_dir $R/runs/f3-eager-256 --height 256 --width 256 \
  --max_sequence_length 80 --env_name f3

# eager_fp8
$PY $T2I/bench_torch.py --model flux3-image-klein --mode eager_fp8 \
  --model_dir $R/models/flux-3-image-klein --latents_dir $R/flux_latents \
  --out_dir $R/runs/f3-eager_fp8-256 --height 256 --width 256 \
  --max_sequence_length 80 --env_name f3

# trt_fp16 (cold, then warm, same --cache_dir)
for state in cold warm; do
  $PY $T2I/bench_torch.py --model flux3-image-klein --mode trt_fp16 \
    --model_dir $R/models/flux-3-image-klein \
    --nv_demo_dir $R/src/TensorRT-RTX/demo/flux2 \
    --latents_dir $R/flux_latents \
    --cache_dir $R/cache/f3-trt_fp16-256 --cache_state $state \
    --out_dir $R/runs/f3-trt_fp16-256-$state \
    --height 256 --width 256 --max_sequence_length 80 --env_name f3
done
```

## `bench_litert.py`

Runs `omni_runner` once for one configuration, has it generate all images in
that one process, and writes the same run directory as `bench_torch.py`.

```
<prefix...> <runner> --model_name=... --model_path=... --backend=...
    [--litert_dispatch_lib_dir=...] --cache_dir=<runner_cache_dir>
    --img_size=<H> --steps=<steps> --seed=0 --num_images=<N>
    --prompts_file=<prompts> --init_latent_path=<latents file>
    --output_path=<out_dir>/images/img.png <extra...>
```

The runner prints one `OMNI_T2I_TIMING {json}` line per image on stdout, with
`img_size`, `steps`, `seed`, `init_ms`, `text_encode_ms`, `denoise_step_ms`,
`vae_decode_ms` and `total_ms`. Image `i` must report seed `i`. The timings in
the result are these numbers, copied: `init.total_ms` is the runner's
`init_ms`, and `total_ms` is the runner's own total (it may exceed the sum of
the phases). The driver itself measures only VRAM, tracking the runner's
process, and wall time. Extra keys of a line are kept in `images[i].extra`.
A marker counts only as a word of its own (at the start of the line or after
white space, and followed by white space), so `OMNI_T2I_TIMING_ENABLED=1` is
an ordinary line; the first marker of a line decides what the line is.

Nothing is dropped silently. A timing line that does not parse or does not
match the request, a missing line, a PNG that is missing, wrongly sized,
unreadable or cannot be decoded, a non-zero exit status or a timeout fails
the run: exit 4 if no valid timing line was seen, else 5. A teardown step
that raises is recorded as `FINALIZE_STEP_FAILED:<step>` and does not change
the outcome. `runner_stdout.log`, `runner_stderr.log` and `runner_argv.json`
keep the runner's output and command line verbatim.

```
bench_litert.py --runner FILE --model_path FILE
  --latents_dir DIR | --latents_file FILE
  --out_dir DIR --runner_cache_dir DIR --cache_state {cold,warm}
  --height H --width W --max_sequence_length {80,256,512}
  [--model flux2-klein-4b] [--model_name flux2-klein] [--backend npu]
  [--litert_dispatch_lib_dir DIR]
  [--num_warmup 2] [--num_timed 10] [--steps N] [--env_name NAME]
  [--variant LABEL] [--label KEY=VALUE]... [--child_env KEY=VALUE]...
  [--runner_prefix ARG]... [--extra_runner_arg ARG]... [--timeout_s 1800]
  [--prompts FILE] [--gpu_index 0] [--vram_interval_ms 100]
  [--strict_gpu_idle] [--force] [--dry_run] [--no_capture_console]
```

-   `--height` and `--width` must be equal; a bundle is built for one size.
-   `--max_sequence_length` is a label: the bundle fixes the text length. It
    is recorded so the run can be matched with the PyTorch rows.
-   `--label precision.<stage>=...`, `accelerator.<stage>=...` (stages
    `text_encoder`, `transformer`, `vae`) and `settings.<name>=...` fill the
    comparison tables with what the runner cannot report itself; anything not
    given reads `unknown`.
-   `--runner_cache_dir` is passed to the runner as `--cache_dir`; the runner
    keeps all its persistent caches there. `cold` empties it, `warm` requires
    the caches of a previous run of the same configuration.
-   Configuration id:
    `litert-<backend>[-<variant>]-<model>-<H>x<W>-t<L>-<env>-<cache state>`.
-   `--model` is the name of the model in the benchmark, the same as on the
    PyTorch side, so that both land in the same report tables; `--model_name`
    is what the runner is given.

From the runner's stderr the driver records, on a best effort basis, the
TensorRT-RTX runtime version and library, every `OMNI_NPU_GRAPH` line, the
number of compiled partitions, the engine build time, AOT artifacts persisted
and mapped, and lines about CUDA graphs (`software.runner`). Warnings:
`NPU_GRAPH_NOT_FULLY_ACCELERATED:<name>`, `WARM_RUN_COMPILED_PARTITIONS` (a
warm run that still compiled), `INIT_MS_NOT_CONSTANT`,
`PIXEL_STATS_UNAVAILABLE` (NumPy or Pillow is not installed, so images are
not checked for being flat), and the GPU warnings of `bench_torch.py`.

On the lab machine:

```
for state in cold warm; do
  $PY $T2I/bench_litert.py --runner $R/bin/omni_runner \
    --model_path $R/models/flux2-klein-4b.litertlm \
    --litert_dispatch_lib_dir $R/bin \
    --latents_dir $R/flux_latents \
    --runner_cache_dir $R/cache/litert-256-ga --cache_state $state \
    --out_dir $R/runs/litert-256-ga-$state \
    --height 256 --width 256 --max_sequence_length 256 --env_name ga \
    --label precision.transformer=int4 --label accelerator.transformer=tensorrt-rtx
done
```

The label values above are examples; use what the bundle and the build
really are.

### Runner `--model_name`, `bonsai-flux2` and hill-climb drops

If `--model_name` is omitted, `bench_litert.py` derives it from `--model` via
`RUNNER_MODEL_NAMES` (an explicit `--model_name` always wins; an unlisted
`--model` is forwarded unchanged):

| `--model` | Default `--model_name` |
|---|---|
| `flux2-klein-4b` | `flux2-klein` |
| `flux3-image-klein` | `flux3-klein` |
| `bonsai-flux2` | `bonsai-flux2` |

`bonsai-flux2` runs on the LiteRT backend at 256x256, 4 denoising steps
(`guidance_scale=1.0`) and text length 256, using the same `prompts.txt` and
`init_latents_h256_w256_k16.npy` as FLUX.2 R256. Its configuration id is
`litert-<backend>[-<variant>]-bonsai-flux2-256x256-t256-<env>-<cache state>`.

A hill-climb drop is recorded by passing `--variant drop<N>` (optionally
`drop<N>-<suffix>`):

```
for state in cold warm; do
  $PY $T2I/bench_litert.py --runner $R/bin/omni_runner \
    --model bonsai-flux2 --model_path $R/models/<bundle> \
    --litert_dispatch_lib_dir $R/bin --latents_dir $R/flux_latents \
    --runner_cache_dir $R/cache/litert-bonsai-256-drop5-ea \
    --cache_state $state --out_dir $R/runs/litert-bonsai-256-drop5-ea-$state \
    --height 256 --width 256 --max_sequence_length 256 \
    --variant drop5 --env_name ea
done
```

## `compare_images.py`

```
compare_images.py --ref RUN_DIR --test RUN_DIR [--test RUN_DIR]... --out_dir DIR
                  [--include_warmup] [--thumb 256] [--columns 4]
```

Compares the images of each test run with those of the reference run, pair by
pair by image index. Two runs are comparable only if they generated the same
thing: same model, image size, text length and step count, same prompt file and
latent file (by sha256) and, per image, the same seed, prompt index and latent
slice. Otherwise the tool exits with status 3 and names the first difference.
A failed run, a missing PNG, a PNG that is no longer the file the run wrote
or one that cannot be read or decoded is an error too (exit 3), not a skip;
so is an `--out_dir` that cannot be written. Warm-up images are left out
unless `--include_warmup` is given.

Per pair, over 8-bit RGB (an alpha channel is dropped):

-   `mse`, and `psnr_db = 10 * log10(255^2 / mse)`, `null` for identical
    images;
-   `ssim`: 7x7 uniform window over all fully contained positions,
    `K1 = 0.01`, `K2 = 0.03`, `L = 255`, sample variance and covariance, mean
    over positions and then over the three channels. These are the defaults of
    `skimage.metrics.structural_similarity(a, b, channel_axis=2,
    data_range=255)`; the test checks the implementation against it.

Written to `--out_dir`:

-   `compare__<test config id>__vs__<ref config id>.json` (schema
    `t2i-bench-compare/1`): both runs with the sha256 of their `result.json`,
    every pair, and a summary (`n`, `n_identical`, median and minimum PSNR
    over the pairs that are not identical, median and minimum SSIM);
-   `sheet__<config id>.png` per run: thumbnails labelled with the image
    index;
-   `side_by_side.png`: one row per image, one column per run, reference
    first.

## `report.py`

```
report.py --results PATH [PATH]... [--compare PATH]... [--env_reports PATH]...
          --out report.md [--ledger report.json] [--hillclimb_ledger FILE]
          [--record_drops] [--include_informal] [--claim_text TEXT]
          [--claim_source TEXT]
report.py --verify_ledger FILE [--source_ledger FILE]...
```

Reads every `result.json` below the `--results` paths (`attempts/` directories
are skipped), the `compare__*.json` files and environment reports, and writes
one Markdown report plus a ledger of its numbers.

-   A row is a configuration on one GPU: backend, mode, variant, model,
    resolution, text length and environment. Its cold and warm runs are
    joined: steady-state numbers come from its latest formal run (a warm one
    if there is one), init times from each cache state.
-   There is one headline table per GPU, model and resolution. Speedups are
    the eager median divided by the row's median, against the eager row of
    the same table (the same environment if there is one); without an eager
    row the cells read `n/a (no eager row)`.
-   Repeatability: the GPU is shared, so every configuration is run at least
    twice. All formal runs of a configuration are repeats of each other,
    whatever their cache state; `repeat spread` is `max / min - 1` of their
    end-to-end medians. Above 3 % the row is marked `UNSTABLE` and is left out
    of the claim section; with one formal run the cell reads `single run`.
    `eager` therefore needs two runs with the same configuration and
    different `--out_dir`.
-   Runs that are not formal stay out of the headline tables unless
    `--include_informal` is given. A failed configuration is a row marked
    `FAILED` with the first line of its error. A result file that does not
    validate is listed under "Rejected inputs", never dropped.
-   The claim section sets the measured speedups next to `--claim_text` and
    quotes NVIDIA's README figures as context only: they were measured on
    another GPU.
-   PSNR and SSIM columns are filled from compare files whose reference is an
    eager run of the same table.
-   Whether a row generated the right images is checked only where a compare
    file against the eager row is given (`compare_images.py`). A row whose
    median SSIM against eager is below 0.30 is marked `IMAGE MISMATCH`:
    unrelated pictures and noise score below that value, quantized models that
    follow the prompt score well above it. A dash in the PSNR and SSIM columns
    means the images of that row were not checked.
-   Peak VRAM: for a run with the warning `GPU_SHARED_MEMORY_CHANGED` the
    headline cell is the peak of the benchmark's own processes
    (`process_peak_mib`), marked `(own process)`, because the device-wide peak
    above idle then contains what other jobs allocated; the VRAM table prints
    `not trustworthy` in place of the above-idle figures of that run.
-   A compare file or environment report that lacks a field the report reads
    is an error (exit 3) naming the file and the field. The report and the
    ledger are written together or not at all; `--out` must not end in `.json`
    unless `--ledger` names another file.

Every number printed is first recorded in the ledger (`t2i-bench-ledger/1`)
with the file and JSON pointer of each value it was computed from and the
name of the formula (`identity`, `ms_to_s`, `ratio`, `spread_pct`,
`sum_median_ms_to_s`, `ms_to_target`, `delta`, or `quoted` for figures taken
from a document), and the tables are built from those entries. A reader can
recompute any cell from the raw files.

Number formats: seconds 3 decimals, milliseconds 1, MiB 0, speedups 2 with a
trailing `x`, PSNR 2, SSIM 4.

```
$PY $T2I/report.py --results $R/runs --compare $R/compare --out $R/report.md
```

### Hill-climb toward the 2x to 3x target

Immediately after the claim section, `report.py` emits a hill-climb section
scoring every shown non-eager row with a steady run (plus earlier drops from
`--hillclimb_ledger` whose `(row_id, gpu)` is not in the current results)
against the 2x to 3x speedup target. Each group (`GPU`, `model`, `height`,
`width`, `max_sequence_length`) gets one table ordered by drop number (`#N`
from `--variant drop<N>` or the ledger, rows without a drop number last) then
label:

-   Columns: `drop`, `configuration` (ledger rows end with `(ledger)`),
    `baseline`, `end to end ms (median)`, `speedup vs baseline`, `band`,
    `ms to reach 2x`, `ms to reach 3x`, `speedup vs reference LiteRT`,
    `change vs previous drop` (signed `x` delta vs the best scored row of the
    nearest smaller drop number in the same group), and `status`.
-   Baselines for a results row, first match wins: (1) the eager row of its own
    group `(measured)`; (2) for `bonsai-flux2` (which has no PyTorch row of its
    own), the eager row of `flux2-klein-4b` on the same GPU and image size
    `(measured, cross-model)`; (3) a PyTorch eager reference in
    `--hillclimb_ledger` for the same model/size/text length `(quoted)`;
    (4) the same for `flux2-klein-4b` `(quoted, cross-model)`. Cross-model rows
    also report `speedup vs reference LiteRT` against the fastest scored
    `flux2-klein-4b` LiteRT row in the results, else the fastest highest-drop
    entry in `--hillclimb_ledger`. Cross-model figures compare speed only (no
    PSNR or SSIM).
-   Target bands are computed from the **unrounded** speedup ratio:
    `below 2x` (`< 2.0`), `2x to 3x` (`2.0 <= r <= 3.0`), `above 3x` (`> 3.0`).
    `ms to reach 2x` and `ms to reach 3x` are
    `max(0, row_ms - baseline_ms / target)` via the `ms_to_target` ledger
    formula. Rows marked `UNSTABLE` (themselves or their measured baseline) or
    `IMAGE MISMATCH` appear unscored (`n/a (unstable)` /
    `n/a (image mismatch)`) and are never chosen as the best row or as a
    previous drop.

`report_ledger.json` (schema `t2i-hillclimb-ledger/1`, canonical sorted JSON)
checked in next to `report.py` stores the baseline history across drops:

-   `quoted` entries (all `references` and historical `drops`) cite a source
    ledger id from `sources[]` (pinned by sha256) plus `(source_section,
    source_row, source_column)` and carry `null` `result_sha256` and
    `recorded_utc`. The checked-in file holds the 5 Round-1 PyTorch eager
    references and 7 Drop #4 LiteRT rows on `NVIDIA GeForce RTX 4090` (all in
    the `below` band), derived from the verified Round-1 report ledger.
-   `recorded` drop entries are written by `--record_drops` for scored results
    rows with a `drop<N>` variant. They carry the run's `result_sha256` and
    `recorded_utc` (`finished_utc`) and `null` source fields; re-recording the
    same `(row_id, gpu)` replaces a `recorded` entry, leaves `quoted` entries
    untouched, and is byte-identical on unchanged inputs.

Flags for the hill-climb ledger:

-   `--hillclimb_ledger FILE`: load references and earlier drops from `FILE`.
-   `--record_drops`: requires `--hillclimb_ledger`; upserts scored drop rows
    and writes the report, number ledger, and hill-climb ledger atomically
    together (all or nothing).
-   `--verify_ledger FILE`: stand-alone verification (cannot be combined with
    `--results`/`--out`); checks schema, target bounds, references, drop
    arithmetic, ordering, uniqueness, and path hygiene. Exits 0 with
    `LEDGER_OK <path> references=<n> drops=<m> quoted_checked=<q>`, or 3 on the
    first finding.
-   `--source_ledger FILE`: repeatable with `--verify_ledger`; verifies `FILE`'s
    sha256 is listed in `sources[]` and cross-checks every `quoted` entry for
    that source against `FILE` within `1e-6` ms.

```
# Report with the checked-in hill-climb ledger (read-only).
$PY $T2I/report.py --results $R/runs --compare $R/compare \
  --hillclimb_ledger $T2I/report_ledger.json --out $R/report.md

# Report and record new scored drop<N> rows into a copy of the ledger.
$PY $T2I/report.py --results $R/runs --compare $R/compare \
  --hillclimb_ledger $R/report_ledger.json --record_drops --out $R/report.md

# Verify the checked-in ledger (and cross-check quoted entries against source).
$PY $T2I/report.py --verify_ledger $T2I/report_ledger.json
$PY $T2I/report.py --verify_ledger $T2I/report_ledger.json \
  --source_ledger $R/final_89run_report_ledger.json
```

## `env_report.py`

```
env_report.py --out FILE [--env_name NAME] [--pip_check_file FILE]
              [--no_require_cuda] [--probe_timeout_s 180] [--python_cmd ARG]...
```

Reports whether a Python environment can run the PyTorch side. Every probe
runs in its own child interpreter (`<python_cmd> -c <code>`) with a timeout,
in its own process group, so a crash or a hang inside a native library fails
that probe and not the report. `python_cmd` is the running interpreter unless
`--python_cmd` is given, once per word (`--python_cmd=-X` for a word that
starts with a dash).

-   Probes: `torch` (version, CUDA version, device), `diffusers`
    (`Flux2KleinPipeline`), `transformers`, `accelerate`, `safetensors`,
    `huggingface_hub`, `numpy`, `PIL` for the eager mode; `tensorrt_rtx`,
    `torch_tensorrt` (must be built for TensorRT-RTX),
    `modelopt.torch.quantization` and `trt_smoke` for the trt modes.
-   `trt_smoke` is the only probe that proves TensorRT-RTX works on the GPU.
    It exports `Sequential(Linear(8, 8), ReLU())`, compiles it with
    `torch_tensorrt.dynamo.compile(..., min_block_size=1,
    pass_through_build_failures=True)`, fails unless the result holds a
    TensorRT engine module, runs it, and reports the difference to PyTorch
    and which `libtensorrt_rtx` files are loaded. With `--no_require_cuda` it
    is skipped and CUDA is not required.
-   The interpreter's version, path, prefix and the installed versions of the
    benchmark's packages are read by one more child. If that child fails,
    those fields are `null` and `identity` is listed among the failures.
-   Output: a `t2i-env-report/1` JSON file with `env_name`, `python`,
    `executable`, `prefix`, `platform`, `created_utc`, `python_cmd`,
    `ld_library_path`, `packages`, `identity`, `probes` (`ok`, `detail`,
    `returncode`, `stderr_tail` each), `pip_check` and `verdict`
    (`eager_usable`, `trt_usable`, `failures`). `trt_usable` is `null` when
    the imports passed but `trt_smoke` was skipped. On stdout: one
    `ENV_PROBE <name> OK|FAIL|SKIP <detail>` line per probe, then
    `ENV_VERDICT <json>`.
-   Exit status: 0 every probe that ran passed, 2 usage error or `--out`
    cannot be written, 10 a probe or the identity child failed. Nothing is
    interpreted beyond that.

`bench_torch.py` copies `env_name`, `packages` and `verdict` of
`<sys.prefix>/t2i_env.json` into `software.env` when that file exists, and
`report.py --env_reports` lists the reports.

```
LD_LIBRARY_PATH=$SDK/lib:$LD_LIBRARY_PATH $R/venv_ea/bin/python $T2I/env_report.py \
  --out $R/runs/env-ea/t2i_env.json --env_name ea
```

## `setup_env.sh` and `requirements_ga.txt`

```
setup_env.sh --env_dir DIR --wheelhouse DIR --requirements FILE
             [--python EXE] [--env_name NAME]
             [--trt_rtx_override WHEEL_OR_REQUIREMENT]
             [--native_lib_dir DIR] [--no_require_cuda] [--dry_run] [--help]
```

Creates or updates a Python virtual environment for the PyTorch side from a
local wheelhouse without network access, writes `<env_dir>/bin/t2i_python`
(a `/bin/sh` launcher that prepends `--native_lib_dir` to `LD_LIBRARY_PATH`
when given and `exec`s `<env_dir>/bin/python`), records `pip check` and
`pip freeze`, and verifies the result with `env_report.py`. All output also
goes to `<env_dir>/setup.log`.

-   If `python -m venv` cannot provide `pip`, the script falls back to
    `--without-pip` and bootstraps `pip` from a `pip-*.whl` file in the
    wheelhouse (exit 4 if none is there).
-   `--trt_rtx_override` uninstalls every installed distribution matching
    `^tensorrt[-_]rtx` (case-insensitive) and installs the override from the
    wheelhouse (`--no-deps` for a `.whl` path). Dependency conflicts reported
    by `pip check` are expected for an override: they are logged into
    `pip_check.txt` and do not fail setup.
-   Re-running on an existing environment directory repeats package
    installation, launcher creation and verification in place, so one venv
    can be switched between `ga`, `ea` and `ga17` when disk is short.
-   `--dry_run` prints each command as `+ <shell-quoted argv>` and creates
    nothing.

Environments:

| Name | Override flags on top of `requirements_ga.txt` |
|---|---|
| `ga` | none |
| `ea` | `--trt_rtx_override <sdk>/python/tensorrt_rtx-1.8.1.40-cp312-none-linux_x86_64.whl --native_lib_dir <sdk>/lib` |
| `ga17` | `--trt_rtx_override tensorrt-rtx-cu12==1.7.1.116` |

Exit status: 0 verified, 2 usage, 3 missing input, 4 no `pip` and no
`pip-*.whl`, 5 install failed, 10 installed but a probe of `env_report.py`
failed.

## `make_latents.py`

```
make_latents.py --out_dir DIR [--resolutions 256x256,512x512,1024x1024] [--k 16] [--overwrite]
make_latents.py --out_dir DIR --pattern [--resolutions ...] [--k 16]
make_latents.py --out_dir DIR --verify
make_latents.py --out_dir DIR --verify_regenerate
```

-   The default action draws the random files (needs torch and NumPy) and
    writes `latents_manifest.json`. An existing identical file is left alone;
    a different one is an error unless `--overwrite` is given.
-   `--pattern` writes the pattern files with the standard library only.
-   `--verify` checks header, size and sha256 of every manifest entry with the
    standard library only.
-   `--verify_regenerate` runs `--verify`, then redraws the random files with
    the local torch and prints `REGENERATE_MATCH <file>` or
    `REGENERATE_MISMATCH <file>`. Only the float32 values are compared, not
    the `.npy` header. A mismatch means this torch build must not be used to
    produce the files; the distributed bytes stay the canonical ones.

Exit status: 0 success, 2 usage error, 3 verification or I/O failure.

The standard-library tests run with a bare interpreter from the copied tree
(layout as in "Running the files"):

```
python3 -B $T2I/t2i_protocol_test.py
```
