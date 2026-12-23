# SeedVR2 video restoration benchmark

Measures SeedVR2-3B one-step video restoration (super-resolution of a degraded
clip) on one NVIDIA GPU with backends that are given the same input clip and
the same noise:

| Backend | What runs the model |
|---|---|
| PyTorch eager | The upstream `ByteDance-Seed/SeedVR` code, loaded from a checkout |
| LiteRT | LiteRT's NVIDIA (TensorRT-RTX) backend, driven through a runner program |

Linux only. Nothing is downloaded at run time: every model file, upstream
checkout, inputs directory and runner is passed as a path.

## Running the files

Every import between files of this folder is absolute from the root of the
source tree. Run the files with a Python interpreter on the lab machine, from
a copy of this folder that keeps its path from that root. Set `PYTHONPATH` to
the directory that holds the top-level package of the imports. No
`__init__.py` files are needed (namespace packages).

```
R=<root on the lab machine>
PKG=litert/vendors/nvidia/benchmark/video/seedvr2
mkdir -p "$R/bench/$(dirname $PKG)"
cp -r <source tree>/$PKG "$R/bench/$PKG"
V2V=$R/bench/$PKG
export PYTHONPATH=$R/bench
```

The lab environment has no absl, so the scripts use `argparse`, `logging` and
`unittest`.

## Files

| File | Purpose |
|---|---|
| `protocol.py` | Profiles, `.npy` header reader and writer, inputs manifest, clip schedule, configuration id, runner command line and timing line, parity levels. Standard library only. |
| `make_video_inputs.py` | Writes and verifies the inputs directory of a profile. NumPy and Pillow; `--verify` needs neither. |
| `timing.py` | Stage recorder, per-clip timing, statistics, protocol checks. Standard library only. |
| `vram.py` | `nvidia-smi` sampler, GPU queries, VRAM summary. Standard library only. |
| `result.py` | Result schema and validation, atomic write, run directory and cache directory rules, exit codes. Standard library only. |
| `run.py` | Steps every driver performs the same way: input checks, GPU snapshot and warnings, closing the VRAM sampler, writing the result. Standard library only. |
| `bench_seedvr2_torch.py` | PyTorch side: runs the upstream SeedVR code from a checkout, `eager` or `compile`. |
| `bench_seedvr2_litert.py` | LiteRT side: drives the runner program and records what it reports. |
| `compare_videos.py` | PSNR, SSIM and temporal metrics between the clips of two runs, contact strips. NumPy and Pillow. |
| `report.py` | Markdown report and number ledger from run directories and compare files. Standard library only. |
| `requirements_seedvr2.txt` | Pinned package versions of the lab environment of the PyTorch side. |
| `testing.py`, `testdata/` | Test helpers and fake programs (`fake_nvidia_smi.py`, `fake_v2v_runner.py`). |

## Protocol

One process restores `W + N` clips in a row. Clip `i` has seed `i`, encodes the
canonical input tensor of its profile and starts the diffusion transformer
from slice `i` of the canonical noise file; the schedule never wraps
(`W + N <= K`). Clips `0 .. W-1` are warm-up and are in no statistic.

A run is **formal** if `W >= 2`, `N >= 5`, the batch is 1, there is 1 denoising
step, VRAM was sampled at 5 Hz or faster, no output is degenerate and no
setting of the model departs from the protocol. Otherwise the result lists
the violations (`NUM_WARMUP_LT_2`, `NUM_TIMED_LT_5`, `STEPS_NOT_1`,
`BATCH_NOT_1`, `VRAM_RATE_LT_5HZ`, `VRAM_UNAVAILABLE`, `DEGENERATE_OUTPUT`,
`COLOR_FIX_ON`).

### Profiles

A profile fixes the shape of the clips. `T` is the number of frames
(`T = 4k + 1`, so the model pads nothing), the model size is a multiple of 16
(so the model crops nothing), and the low-resolution clip is the model size
divided by 1, 2 or 4.

| Profile | Frames | Low resolution | Model input and output | |
|---|---|---|---|---|
| `t5_720p` | 5 | 360x640 | 720x1280 | formal, primary |
| `t5_512` | 5 | 256x256 | 512x512 | formal, secondary; smoke runs |
| `t9_720p` | 9 | 360x640 | 720x1280 | optional |
| `t9_512` | 9 | 256x256 | 512x512 | optional |

A custom profile is named `t<T>_<H>x<W>`. The latent of one clip has shape
`(16, (T - 1) / 4 + 1, H / 8, W / 8)`.

### Inputs directory

One directory per profile, described by `inputs_manifest.json`
(`v2v-inputs/1`), which lists every file with its dtype, shape, size and
sha256. The drivers verify all of it before they start.

| File | dtype, shape | Content |
|---|---|---|
| `reference_u8.npy` | `\|u1` `[T,H,W,3]` | Clean synthetic clip (ground truth) |
| `lr_u8.npy` | `\|u1` `[T,h,w,3]` | Degraded low-resolution clip |
| `input_u8.npy` | `\|u1` `[T,H,W,3]` | `lr_u8` resized to the model size |
| `input_f32.npy` | `<f4` `[1,3,T,H,W]` | `input_u8 / 127.5 - 1.0`, the model input |
| `dit_noise_f32.npy` | `<f4` `[K,16,t,H/8,W/8]` | Start noise of the transformer, slice `k` for clip `k` |
| `vae_eps_f32.npy` | `<f4` `[K,16,t,H/8,W/8]` | Noise of the VAE posterior, slice `k` for clip `k` |
| `lr/frame_0000.png` ... | PNG RGB, uncompressed | The frames of `lr_u8` |

The manifest has no timestamp, host name or path. Its `content_id` is the
sha256 of the JSON text (no white space) of the `[file, sha256]` pairs sorted
by file name; two runs are comparable only if their inputs have the same
`content_id`.

### Timing

A clip has three stages. At every border the GPU is synchronised before the
clock is read; the stages are contiguous.

| Border | Stage it closes | Content of the stage |
|---|---|---|
| `b0` | | The input tensor is on the host |
| `b1` | `vae_encode_ms` | Host input tensor to the scaled latent (compute only) |
| `b2` | `dit_ms` | Noise and condition assembly, one transformer call, Euler endpoint (compute only) |
| `b3` | `vae_decode_ms` | Latent to decoded frames in `[-1, 1]` (compute only) |

In every offload mode, stage times are **compute-only**: each device move
(`.to()`) synchronises the GPU before and after the move, sums into
`offload_ms`, and is excluded from the open stage. `total_ms` is the
compute-only end-to-end sum (`vae_encode_ms + dit_ms + vae_decode_ms`);
`wall_ms = b3 - b0 = total_ms + (offload_ms or 0)`. Speedups always compare
compute-only `total_ms`; moving models between devices is reported as offload
and is never counted for or against a backend. Converting the frames to 8 bits
and writing files are measured separately after `b3` and are not part of
`total_ms` or `wall_ms`. Statistics are median, mean, min, max, sample
standard deviation and count over the timed clips.

### Runner contract

The LiteRT driver starts the runner once for all clips of a run. The command
line is data (`protocol.DEFAULT_RUNNER_ARGV`, replaceable by a JSON file):

```
--model_name={model_name} --model_path={model_path} --backend={backend}
[--litert_dispatch_lib_dir={dispatch_dir}] --cache_dir={cache_dir}
--input_video_path={input_f32} --init_noise_path={dit_noise}
--vae_posterior={vae_posterior} [--vae_eps_path={vae_eps}]
--num_frames={frames} --height={height} --width={width} --steps={steps}
--seed=0 --num_videos={num_clips} --output_path={output}
```

`{output}` is `{out_dir}/outputs/clip.npy`; with more than one clip the runner
writes `clip_000.npy`, `clip_001.npy`, ... The runner neither resizes nor
crops: it encodes `input_f32.npy` as it is, uses slice `i` of
`dit_noise_f32.npy` as the start noise of clip `i` (channels first), and
writes clip `i` as a `.npy` file, format 1.0, `|u1` `[T,H,W,3]` RGB with
`u8 = rint((clip(x, -1, 1) * 0.5 + 0.5) * 255)`.

The runner prints one line per clip on stdout:

```
OMNI_V2V_TIMING {"frames":T,"height":H,"width":W,"steps":1,"seed":i,"init_ms":..,"vae_encode_ms":..,"dit_ms":..,"vae_decode_ms":..,"total_ms":..}
```

All ten keys are required; the first five are integers, the others finite
milliseconds `>= 0`. The payload is strict JSON: a line with `NaN` or
`Infinity` in it, in any key, is rejected like any other malformed line. `init_ms` is the creation of the engines and sessions
(the same on every line); the stage times are those of the table above; clip
`i` reports `seed == i`. `total_ms` may exceed the sum of the three stage
times but must not be less than it. `num_frames` is accepted for `frames`,
`denoise_ms` for `dit_ms`, and a `denoise_step_ms` list of `steps` numbers for
`dit_ms` (its sum). Other keys are kept. The marker is a word of its own and may follow
a log prefix; the payload is one JSON object.

Before it creates the engines the runner may print one
`OMNI_V2V_CONFIG {...}` line with any JSON object; its `precision`,
`accelerator` and `settings` objects fill labels the command line left
unknown.

### Parity

A comparison of a run with the eager run is classified from its per-frame
metrics on 8-bit RGB:

| Level | Condition |
|---|---|
| `identical` | Every frame is identical |
| `mismatch` | Median SSIM `< 0.30`; the row gets no speedup |
| `strict` | Median PSNR `>= 30 dB`, median SSIM `>= 0.90`, minimum frame SSIM `>= 0.80`, median temporal SSIM `>= 0.80` |
| `loose` | Everything else |

`strict` is expected of engines without weight quantization; `loose` is
acceptable only for weight-quantized bundles. These are initial values.

## What upstream does (M1-M14)

The PyTorch side runs the upstream code of `ByteDance-Seed/SeedVR` at commit
`e4de8c24441a67e1b7df56abea10645059bb1185`
(`projects/inference_seedvr2_3b.py`, `projects/video_diffusion_sr/infer.py`,
`configs_3b/main.yaml`). This is what that code does for one clip; the next
section lists where the benchmark departs from it.

-   **M1 Setup.** `load_config('./configs_3b/main.yaml')`, relative to the
    working directory; `VideoDiffusionInfer(config)`;
    `init_torch(cudnn_benchmark=False, timeout=3600 s)` (TF32 on, an NCCL
    process group of world size 1); `configure_dit_model(device="cuda",
    checkpoint=...)` (fp32 state dict); `configure_vae_model()` (the VAE in
    bf16, causal slicing with `split_size=4`);
    `vae.set_memory_limit(conv_max_mem=0.5, norm_max_mem=0.5)`.
-   **M2 Run parameters.** `cfg_scale=1.0`, `cfg_rescale=0.0`,
    `sample_steps=1`, `seed=666`; schedule `lerp` with `T=1000`, sampler
    `euler`, prediction `v_lerp`, timesteps `uniform_trailing`: one step at
    `t=1000`.
-   **M3 Text.** Fixed embeddings `pos_emb.pt` and `neg_emb.pt`; with
    `cfg_scale == 1.0` only the positive branch runs. There is no text
    encoder.
-   **M4 Preprocess.** Frames `uint8 / 255` on the device, bicubic resize to
    the target area, clamp, centre crop to multiples of 16, normalise to
    `[-1, 1]`, `t c h w -> c t h w`.
-   **M5 Temporal padding.** One frame is left alone; up to 4 frames are
    padded to 5; otherwise the clip is padded until `(t - 1) % 4 == 0`. The
    padding repeats the last frame and the output is trimmed again.
-   **M6 VAE encode**, without autocast: the input in bf16;
    `vae.encode(x)` returns a sample of the posterior (CUDA random numbers);
    `b c t h w -> b t h w c`; times `0.9152`. Per clip
    `[t, H/8, W/8, 16]` with `t = (T - 1) / 4 + 1`.
-   **M7 Noise.** The start noise and an augmentation noise are drawn with
    `randn_like` on the device. The augmentation noise is scaled by 0 and has
    no effect.
-   **M8 Condition.** `get_condition(noise, task="sr", latent_blur=latent)`:
    `[t, h, w, 17]`, the latent in the first 16 channels and ones in the
    last.
-   **M9 Sampling**, under `torch.no_grad()` and bf16 autocast:
    `runner.inference(noises, conditions, dit_offload=True, texts_pos,
    texts_neg)`; the transformer reads the noise and the condition
    concatenated (33 channels) and runs once; the Euler sampler returns
    `x_0 = x_t - prediction`.
-   **M10 VAE decode**, inside the same autocast: `latent / 0.9152`, decode,
    `[3, T, H, W]`.
-   **M11 Device moves per clip.** `dit.to("cpu")`, `vae.to(device)`, encode,
    `vae.to("cpu")`, `dit.to(device)`; inside `inference`: sample,
    `dit.to("cpu")`, `vae.to(device)`, decode, `dit.to(device)`; then
    `dit.to("cpu")`.
-   **M12 Post.** `c t h w -> t c h w`, trim, an optional wavelet colour fix
    only if `projects/video_diffusion_sr/color_fix.py` exists (the repository
    does not contain it), `t c h w -> t h w c`,
    `sample.clip(-1, 1).mul_(0.5).add_(0.5).mul_(255).round()`, `uint8`.
-   **M13 Environment.** Python 3.9 or 3.10, `torch 2.4.0+cu121`,
    `flash-attn 2.5.9.post1` (every attention), `apex 0.1`
    (`FusedRMSNorm`, `FusedLayerNorm`), `diffusers 0.33.1`, `einops 0.7.0`,
    `omegaconf 2.3.0`, `rotary-embedding-torch 0.5.3`.
-   **M14 Memory.** Upstream keeps DiT weights in fp32 (~12.64 GiB; bf16 only
    through autocast) and the VAE in bf16 (~0.47 GiB), and
    `models/dit_v2/rope.py` (`NaMMRotaryEmbedding3d.get_freqs`) calls
    `get_axial_freqs(1024, 128, 128)` (`[1024, 128, 128, 126]` = 7.875 GiB in
    fp32 / 3.94 GiB in bf16), `@lru_cache`d per RoPE instance on GPU for two
    window methods (`win`, `swin`). Those two cached tables alone consume
    ~15.75 GiB in fp32 (or ~7.88 GiB if cast to bf16) for the life of the
    process even while the DiT is offloaded, causing 24 GB GPUs to OOM even on
    `t5_512`.

## Where the benchmark departs from upstream (D1-D8)

Each result lists the deviations in effect in `config.deviations`.

-   **D1 Input.** The clip the VAE encodes is the canonical tensor
    `input_f32.npy`, not a video file resized on the device (M4). Every
    backend reads the same bytes.
-   **D2 Noise.** The start noise of the transformer is slice `i` of
    `dit_noise_f32.npy`. The VAE latent is the mean of the posterior
    (`--vae_posterior mode`, deterministic; upstream samples), or
    `mean + std * eps` with slice `i` of `vae_eps_f32.npy`
    (`--vae_posterior sample`). The augmentation noise, which has no effect,
    is not drawn.
-   **D3 Residency.** `--offload none` (default, formal) keeps the
    transformer and the VAE on the GPU and skips M11. `--offload swap` keeps
    the VAE on the GPU and moves only the DiT around sampling (2 moves per
    clip: `dit.to(device)` before sampling and `dit.to("cpu")` right before
    the `dit` border, so `vae_decode` runs without the DiT on GPU).
    `--offload upstream` performs M11 literally. Both `swap` and `upstream`
    require `--variant`; move times are excluded from stage times and reported
    in `offload_ms`.
-   **D4 Output.** The 8-bit conversion and the file writing are timed
    separately from the three stages; clips are written as lossless `.npy`
    files (and PNG frames with `--write_png`), not as a video file.
-   **D5 Process.** One process and one GPU; the models are loaded once; the
    driver sets `MASTER_ADDR=127.0.0.1` and a free `MASTER_PORT` for the
    process group of M1.
-   **D6 Transformer weights.** `--dit_weights bf16` (default, formal) loads
    the DiT on CPU, casts floating-point parameters only to bf16 (leaving
    buffers such as RoPE frequencies in fp32 so rotary angle math is
    unchanged), then moves the DiT to the GPU when `--offload none` and calls
    `torch.cuda.empty_cache()` once at the end of init. `--dit_weights fp32`
    keeps upstream's fp32 CUDA load and requires `--variant`.
-   **D7 Kernels.** Where `flash_attn` or `apex` cannot be imported, the
    driver registers torch stand-ins (with `ModuleSpec` so
    `importlib.util.find_spec` works) under those names before it imports
    upstream: attention through
    `torch.nn.functional.scaled_dot_product_attention`, one batched call per
    group of equally long segments; `FusedRMSNorm` as
    `x * rsqrt(mean(x.float() ** 2) + eps)` in the dtype of `x`, times the
    weight; `FusedLayerNorm` as `torch.nn.LayerNorm`. The result records the
    kernels that ran (`settings.attention_kernel`, `settings.norm_kernel`).
-   **D8 Bounded RoPE table.** `--rope_table bounded` (default, formal)
    replaces `models.dit_v2.rope.NaMMRotaryEmbedding3d.get_freqs` for the
    duration of the run so it requests `get_axial_freqs(max(l + f), max(h),
    max(w))` and `get_axial_freqs(max(l))` over the clip's windows instead of
    upstream's fixed `(1024, 128, 128)` / `1024`. Exact for `freqs_for="lang"`
    (checked at init, exit 4 on failure) and restored in `close()`.
    `--rope_table upstream` keeps upstream's fixed table and requires
    `--variant`.

## Result files

Every run, failed or not, writes a run directory:

```
result.json                 v2v-bench-result/1
run.log console.log         log of the driver; stdout and stderr of the process
vram_samples.csv vram_process_samples.csv
outputs/clip_<iii>.npy      |u1 [T,H,W,3] RGB, one per clip
attempts/attempt_NNN/       earlier failed attempts of the same directory
runner_stdout.log runner_stderr.log runner_argv.json   (LiteRT side)
```

`result.json` has the sections `schema`, `status`, `error`, `run`, `config`,
`inputs`, `software`, `gpu`, `init`, `clips`, `summary`, `vram`, `cache` and
`warnings`; every key is always present. A clip record has the compute-only
stage times `vae_encode_ms`, `dit_ms`, `vae_decode_ms` and `total_ms`, the
border-to-border `wall_ms`, the separate `offload_ms`, `postprocess_ms` and
`write_ms`, the output file with its sha256 and pixel statistics. Summary
statistics cover `e2e_ms`, the three stages, `offload_ms` (`null` when no
timed clip offloaded) and `wall_ms`. `result.validate` recomputes the summary
from the clips; for a PyTorch run `total_ms` must equal the sum of the stages
and `wall_ms` must equal `total_ms + (offload_ms or 0)` within 0.01 ms; for a
LiteRT run `total_ms` must not be less than the stage sum, `wall_ms` must
equal `total_ms` within 0.01 ms, and `offload_ms` must be `null`.

A finished run of the same configuration and inputs is not repeated
(`ALREADY_COMPLETE`); another configuration in the same directory is refused
unless `--force` is given. When run as a program a driver redirects its stdout
and stderr into `console.log` and prints as last line
`RESULT <result.json> status=<ok|failed> exit=<status>`.

Exit status of the drivers: 0 success, 1 internal error, 2 usage, 3 preflight
failure, 4 backend init failure (LiteRT: the runner failed before its first
valid timing line), 5 failure while generating. The other tools exit with 0,
2 (usage) or 3 (an input or output is wrong).

VRAM is sampled with `nvidia-smi` for the whole run (default every 100 ms):
the device's used memory above the idle baseline, and the memory of the
benchmark's own processes. The PyTorch side adds torch's peak allocation of
the run and of each stage.

## `bench_seedvr2_torch.py`

```
bench_seedvr2_torch.py --seedvr_dir DIR --dit_checkpoint FILE --vae_checkpoint FILE
  --inputs_dir DIR --out_dir DIR [--mode {eager,compile}] [--offload {none,swap,upstream}]
  [--vae_posterior {mode,sample}] [--dit_weights {bf16,fp32}] [--color_fix {off,wavelet}]
  [--rope_table {bounded,upstream}] [--kernels {auto,upstream,shim}] [--write_png]
  [--allow_unpinned_upstream] [--num_warmup 2] [--num_timed 5] [--steps 1]
  [--variant LABEL] [--env_name NAME] [--gpu_index 0] [--vram_interval_ms 100]
  [--nvidia_smi_cmd ARG]... [--strict_gpu_idle] [--force] [--dry_run]
  [--no_capture_console]
```

-   `--seedvr_dir` is a checkout of the upstream repository. Nine of its
    files are pinned by sha256; a missing or different file is a preflight
    failure that names it, unless `--allow_unpinned_upstream` is given (then
    the result carries the warning `UPSTREAM_UNPINNED`). Nothing of upstream
    is copied into this folder, and `projects/inference_seedvr2_3b.py` is
    never imported: the driver calls the functions that script calls.
-   `--mode compile` wraps the transformer in `torch.compile`. There is no
    TensorRT mode: the attention is a custom variable-length CUDA operator
    that the torch TensorRT front ends do not convert.
-   `--kernels auto` (default) uses the real `flash_attn` and `apex` when
    they can be imported and the stand-ins of D7 otherwise; `upstream` makes a
    missing package an init failure; `shim` always uses the stand-ins.
-   `--color_fix wavelet` needs upstream's optional `color_fix.py`; the run
    is then not formal (`COLOR_FIX_ON`), because the LiteRT side has no
    colour fix.
-   Any of `--offload swap`, `--offload upstream`, `--dit_weights fp32`,
    `--color_fix wavelet`, `--vae_posterior sample` or `--rope_table upstream`
    requires `--variant` (otherwise exit 2), so that those runs never share a
    configuration id or report row with the default configuration.
-   **24 GB GPU guidance:** formal rows on a 24 GB GPU use the defaults
    (`--dit_weights bf16 --offload none --rope_table bounded --vae_posterior
    mode`), which keep both models resident for `t5_512` and `t5_720p` and
    keep RoPE buffers in fp32. Use `--dit_weights fp32 --variant fp32w` only
    where fp32 DiT parameters fit (`t5_512` on 24 GB; `t5_720p` sits at the
    24 GB edge). Use `--offload swap --variant swap` as the fallback whenever
    a larger profile or fp32 weights exceed VRAM.
-   `--dry_run` checks every input, prints the plan as one JSON object
    (`config_id`, `config`, `inputs`, `schedule`, `upstream`, `warnings`) and
    creates nothing. It imports neither torch nor NumPy.
-   The configuration id is
    `torch-{mode}[-{variant}]-seedvr2-3b-{profile}-{env_name}-none`.

The stage borders are those of the Timing section. The border between the
transformer and the VAE decoder lies inside upstream's `inference()`; the
driver marks it at the entry of the runner's `vae_decode`, which it wraps on
the instance for the duration of the call. Under `--offload swap`, that
wrapper moves the DiT back to CPU before marking the `dit` border so
`vae_decode` runs without the DiT on GPU. In both `swap` and `upstream`,
every `.to()` move synchronises the GPU before and after, is summed into
`offload_ms`, and is excluded from the open stage so stage times stay
compute-only and `wall_ms = total_ms + offload_ms`.

## `bench_seedvr2_litert.py`

```
bench_seedvr2_litert.py --runner FILE --model_path PATH --inputs_dir DIR --out_dir DIR
  --runner_cache_dir DIR --cache_state {cold,warm} [--model_name seedvr2]
  [--backend npu] [--litert_dispatch_lib_dir DIR] [--runner_profile FILE.json]
  [--vae_posterior {mode,sample}] [--timeout_s 3600] [--label K=V]...
  [--child_env K=V]... [--runner_prefix ARG]... [--extra_runner_arg ARG]...
  [--num_warmup 2] [--num_timed 5] [--steps 1] [--variant LABEL] [--env_name NAME]
  [--gpu_index 0] [--vram_interval_ms 100] [--nvidia_smi_cmd ARG]... [--strict_gpu_idle]
  [--force] [--dry_run] [--no_capture_console]
```

-   The runner is started once, in its own process group, with the command
    line of the Runner contract section. `--runner_profile` replaces that
    command line with the templates of a JSON file
    `{"argv": ["--flag={placeholder}", ...], "output": "{out_dir}/outputs/clip.npy"}`;
    the placeholders are listed in `protocol.RUNNER_PLACEHOLDERS`. A
    malformed file or an unknown placeholder is a usage error.
-   `--cache_state cold` empties `--runner_cache_dir` first (only a directory
    the benchmark created); `warm` requires the cache of the cold run of the
    same configuration. The steady-state numbers of a configuration come
    from its warm run.
-   `--label precision.<stage>=..`, `--label accelerator.<stage>=..` (stages
    `vae_encoder`, `dit`, `vae_decoder`) and `--label settings.<name>=..`
    describe the bundle; what the command line leaves `unknown` is filled
    from the runner's `OMNI_V2V_CONFIG` line.
-   The stage times and the total of a clip are the runner's numbers, copied.
    The output of clip `i` must be a `.npy` file `|u1` `[T,H,W,3]`, or
    `<f4` `[1,3,T,H,W]` or `[3,T,H,W]` in `[-1, 1]`, which is converted to
    8 bits when NumPy is available.
-   A timing line that does not parse or does not match the request, too few
    or too many lines, a non-zero exit status, a timeout, a missing, truncated
    or wrongly shaped output and a flat clip fail the run: exit status 4
    before the first valid timing line, 5 after it.
-   The configuration id is
    `litert-{backend}[-{variant}]-seedvr2-3b-{profile}-{env_name}-{cold|warm}`.

## `compare_videos.py`

```
compare_videos.py --ref RUN_DIR --test RUN_DIR [--test RUN_DIR]... --out_dir DIR
                  [--inputs_dir DIR] [--include_warmup] [--strip_frames 5] [--thumb 256]
```

Pairs the clips of the reference run and of each test run by index. The runs
must have restored the same thing (model, profile, step count,
`vae_posterior`, inputs `content_id`, and per clip seed and noise slice);
otherwise the tool exits with 3 and names the first difference. A failed run
or a missing or changed output file is an error too.

Per frame on 8-bit RGB: `mse`, `psnr_db = 10 * log10(255^2 / mse)` (`null`
for identical frames) and `ssim` (7x7 uniform window, `K1 = 0.01`,
`K2 = 0.03`, `L = 255`, the definition of
`skimage.metrics.structural_similarity`). Per clip, for `t = 1 .. T-1`, the
same metrics between the difference frames
`d[t] = ((f[t] - f[t-1]) + 255) // 2` of the two runs, and
`flicker = mean(|f[t] - f[t-1]|)` with `flicker_ratio = test / ref`.

It writes `compare__<test config id>__vs__<ref config id>.json`
(`v2v-bench-compare/1`) with every frame pair, the per-clip temporal metrics
and a summary that carries the parity level, and per compared clip a contact
strip `strip__<test config id>__vs__<ref config id>__clip<iii>.png`: one row
per sampled frame, the columns `Input LR` (with `--inputs_dir`), the
reference run and the test run. With `--inputs_dir` the compare file also
has `ground_truth`: PSNR and SSIM of the input clip, of the reference run and
of the test run against `reference_u8.npy`.

## `report.py`

```
report.py --results PATH... [--compare PATH...] --out report.md [--ledger report.json]
          [--include_informal] [--claim_text TEXT] [--claim_source TEXT]
```

One headline table per GPU, model and profile. A row is a configuration on one
GPU (the configuration id without the cache state); its cold and warm runs are
joined, and the steady-state numbers come from its latest usable warm run,
else from its latest usable run. The columns: end to end s/clip (median,
compute-only), min - max, n, VAE encode ms, DiT ms, VAE decode ms, offload
s/clip, wall s/clip, output frames/s, speedup vs eager (end to end and DiT,
compute-only), init cold s, init warm s, peak VRAM above idle MiB, PSNR, SSIM
and temporal SSIM vs eager, parity, repeat spread, status. The settings table
records `offload`, `dit_weights`, `rope_table`, `vae_posterior`, kernels and
deviations.

-   Repeat spread is `max / min - 1` over the end-to-end medians of the
    formal runs of a row; above 3 % the row is `UNSTABLE`.
-   Runs that are not formal are hidden unless `--include_informal` is given;
    failed configurations are rows marked `FAILED`; result files that do not
    validate are listed under "Rejected inputs".
-   A row whose compare file against the eager row has a median SSIM below
    0.30 is `VIDEO MISMATCH`: its speedup cells read `n/a (video mismatch)`
    and it is left out of the claim section.
-   The claim section gives, for every other row that is not `UNSTABLE`, the
    end-to-end speedup, its band (`below 2x`, `2x to 3x`, `above 3x`, from
    the unrounded ratio) and `ms to reach 2x = max(0, row ms - eager ms / 2)`.
-   Every printed number is recorded in the ledger (`v2v-bench-ledger/1`)
    with the files and JSON pointers it was computed from and its formula.

## Lab command lines

`$R` is the root on the lab machine, `$V2V` this folder there (see "Running
the files"). The upstream checkout must be at the pinned commit.

```
PY=$R/venv_ea/bin/python
export PYTHONPATH=$R/bench:$R/py_video     # this folder, and the overlay of requirements_seedvr2.txt
SEEDVR=$R/src_video/SeedVR                 # upstream checkout
W=$R/seedvr2_weights                       # seedvr2_ema_3b.pth, ema_vae.pth
IN=$R/v2v_inputs
RUNS=$R/v2v_runs
TORCH="$PY $V2V/bench_seedvr2_torch.py --seedvr_dir $SEEDVR --dit_checkpoint $W/seedvr2_ema_3b.pth --vae_checkpoint $W/ema_vae.pth --env_name ea"
LITERT="$PY $V2V/bench_seedvr2_litert.py --runner $R/bin/<runner> --model_path $R/models/<bundle> --litert_dispatch_lib_dir $R/lib --env_name ea"

# Inputs, once per profile, and their check.
$PY $V2V/make_video_inputs.py --out_dir $IN/t5_720p --profile t5_720p
$PY $V2V/make_video_inputs.py --out_dir $IN/t5_512 --profile t5_512
$PY $V2V/make_video_inputs.py --out_dir $IN/t5_720p --verify

# Smoke runs on 24 GB (default flags: bf16 params + fp32 RoPE, bounded RoPE,
# resident): one clip, no warm-up (not formal).
$TORCH --inputs_dir $IN/t5_512 --out_dir $RUNS/smoke_torch_t5_512 --num_warmup 0 --num_timed 1
$TORCH --inputs_dir $IN/t5_720p --out_dir $RUNS/smoke_torch_t5_720p --num_warmup 0 --num_timed 1

# Optional diagnostics: fp32 weights where they fit (512), swap offload fallback (720p).
$TORCH --inputs_dir $IN/t5_512 --out_dir $RUNS/smoke_torch_t5_512_fp32 --dit_weights fp32 --variant fp32w --num_warmup 0 --num_timed 1
$TORCH --inputs_dir $IN/t5_720p --out_dir $RUNS/smoke_torch_t5_720p_swap --offload swap --variant swap --num_warmup 0 --num_timed 1

# Formal eager runs on 24 GB (defaults), twice.
$TORCH --inputs_dir $IN/t5_720p --out_dir $RUNS/torch_eager_t5_720p_r1
$TORCH --inputs_dir $IN/t5_720p --out_dir $RUNS/torch_eager_t5_720p_r2

# LiteRT: cold, then warm on the same cache directory.
$LITERT --inputs_dir $IN/t5_720p --runner_cache_dir $R/v2v_cache/litert_t5_720p --cache_state cold --out_dir $RUNS/litert_t5_720p_cold
$LITERT --inputs_dir $IN/t5_720p --runner_cache_dir $R/v2v_cache/litert_t5_720p --cache_state warm --out_dir $RUNS/litert_t5_720p_warm

# Compare the warm LiteRT run with an eager run, then the report.
$PY $V2V/compare_videos.py --ref $RUNS/torch_eager_t5_720p_r1 --test $RUNS/litert_t5_720p_warm --out_dir $RUNS/compare --inputs_dir $IN/t5_720p
$PY $V2V/report.py --results $RUNS --compare $RUNS/compare --out $RUNS/report.md
```

## `make_video_inputs.py`

```
make_video_inputs.py --out_dir DIR [--profile NAME | --frames T --lr_size HxW --size HxW]
                     [--k 8] [--content_seed 0] [--overwrite]
make_video_inputs.py --out_dir DIR --verify              # standard library only
make_video_inputs.py --out_dir DIR --verify_regenerate   # make again in memory, compare
```

`--out_dir` is the directory of the profile itself; the default profile is
`t5_720p`. An existing identical file is left alone; a different one is an
error unless `--overwrite` is given, and then nothing is written.
`--verify_regenerate` prints `REGENERATE_MATCH <file>` or
`REGENERATE_MISMATCH <file>` per file (array files by sha256, the PNG frames
by their pixels). Exit status: 0 success, 2 usage, 3 verification or I/O
failure.

The tool writes the PNG frames itself, with filter 0 and stored (uncompressed)
deflate blocks, instead of through a compression library: the output of a
compression library depends on its version and build (some builds even choose
the compression level per process), and the sha256 of every file is part of
`content_id`. Two runs of the tool, in any two processes, write the same bytes.

The files are distributed as bytes; the generator is exact so that anybody can
check them. With `x`, `y` the pixel coordinates at the model size `H x W` and
`t` the frame:

-   **Clean clip** (`reference_u8`), `int64` arithmetic only. The scene moves
    by 3 pixels in `x` and 2 in `y` per frame: `u = x + 3 t`, `v = y + 2 t`.
    -   Ramps: with `tri(n, p) = min(n mod 2p, 2p - n mod 2p)`,
        `R = 48 + tri(u, 128) * 144 // 128`,
        `G = 48 + tri(v, 96) * 144 // 96`,
        `B = 48 + tri(u + v, 160) * 144 // 160`.
    -   Pseudo-texture, added to the three channels:
        `((u * 1103515245 + v * 214013 + u * v * 2654435761 + 12345) >> 16) mod 25 - 12`.
    -   Bands of height `max(H // 4, 8)` in `v`, numbered `(v // height) mod 4`:
        band 1 is a checkerboard of 8-pixel cells
        (`(u // 8 + v // 8) mod 2`: grey 25 or 230); band 3 has vertical
        stripes 4 pixels wide (`(u // 4) mod 2`: `(20, 30, 60)` or
        `(235, 225, 200)`); bands 0 and 2 show the textured ramps.
    -   A solid disc of colour `(220, 64, 40)`, radius `max(min(H, W) // 6, 2)`,
        centre `(W // 4 + t * max(W // 32, 1), H // 2 + t * max(H // 64, 1))`,
        drawn on top.
    -   Clip to `[0, 255]`.
-   **Degradation** (`lr_u8`), integer only: 3x3 binomial blur
    (`[1 2 1] x [1 2 1]`, edges replicated, `(sum + 8) // 16`); box downsample
    by the factor `s` of the profile (`(sum + s * s // 2) // (s * s)`);
    additive noise
    `numpy.random.RandomState(content_seed + 7).randint(-6, 7, size=[T, h, w, 3], dtype=int64)`;
    clip to `[0, 255]`.
-   **Resize** (`input_u8`): per frame
    `PIL.Image.resize((W, H), Image.Resampling.BICUBIC)`; the identity for
    `s = 1`.
-   **Model input** (`input_f32`):
    `input_u8.astype(float32) / float32(127.5) - float32(1.0)`, laid out
    `[1, 3, T, H, W]`.
-   **Noise**: slice `k` of `dit_noise_f32` is
    `numpy.random.RandomState(1000 + k).standard_normal((16, t, H/8, W/8)).astype('<f4')`,
    slice `k` of `vae_eps_f32` uses `RandomState(2000 + k)`. `RandomState` is
    NumPy's legacy generator; its stream is frozen across NumPy versions.

The `.npy` files have the header `numpy.save` writes (format 1.0). The
manifest records the NumPy and Pillow versions that made the files.
