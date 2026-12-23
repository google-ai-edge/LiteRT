# LTX-2.5 Text-to-Video + Audio Benchmark

Self-contained benchmark comparing PyTorch eager (`Lightricks/LTX-2`) and
LiteRT's NVIDIA (TensorRT-RTX) backend on **LTX-2.5 Distilled**
(`ltx-2.5-distilled`) under identical prompts, canonical initial/step noise,
synchronised per-stage timing, VRAM tracking, video+audio quality verification,
and a machine-verifiable report ledger.

## Running the files

Every import between files of this folder is absolute from the root of the
source tree. This package runs directly on a lab GPU host, from a copied tree
that preserves the directory hierarchy from that root:

```bash
export R=/path/to/copied_tree   # holds the top-level package of the imports
export PYTHONPATH="$R"
export PKG=litert/vendors/nvidia/benchmark/video/ltx25
```

- **Standard-library tools** (`bench_ltx25_litert.py`, `report.py`,
  `make_ltx25_inputs.py --verify`, and `bench_ltx25_torch.py --help/--dry_run`)
  run with a bare Python 3 interpreter (no NumPy, Pillow, or torch required).
- **Input generation & comparison** (`make_ltx25_inputs.py`,
  `compare_videos.py`) require NumPy (and Pillow for `compare_videos.py`).
- **PyTorch baseline** (`bench_ltx25_torch.py`) runs in the isolated lab overlay
  described in `requirements_ltx25.txt` (see L11 below).
- **Tests**: each `*_test.py` file runs with the interpreter that the file
  under test needs, for example `python3 -B "$R/$PKG/protocol_test.py"`.

## File table

| File | Role |
|---|---|
| `README.md` | Protocol, upstream LTX-2.5 facts, deviations, CLI reference, and lab commands. |
| `requirements_ltx25.txt` | Exact base + overlay pins for the lab `py_ltx25` environment. |
| `prompts.txt` | Four fixed benchmark prompts (LF, ASCII `[A-Za-z ,.-]`, 1254 bytes). |
| `protocol.py` | Shared constants, profiles, token counts, `.npy`/PNG/WAV stdlib helpers, runner contract, and parity classifiers. |
| `timing.py` | GPU-synchronised per-block / per-step / load-exec-unload timer and formal summary rules. |
| `result.py` | `t2v-bench-result/1` schema, validator, cache/run-dir lifecycle, atomic JSON I/O. |
| `run.py` | Shared input planning, GPU start/end snapshots, and VRAM/result finalization helpers. |
| `vram.py` | `nvidia-smi` background sampler (device-wide and per-process VRAM tracking). |
| `testing.py` | Shared stdlib test fixtures (`program_argv`, tiny inputs, PNG/WAV writers, synthetic results). |
| `make_ltx25_inputs.py` | Deterministic generator & stdlib verifier for `prompts.txt`, 4 noise `.npy` files, and `inputs_manifest.json`. |
| `bench_ltx25_torch.py` | PyTorch eager baseline driver wrapping upstream `Lightricks/LTX-2` (E1–E6). |
| `bench_ltx25_litert.py` | LiteRT T2V runner driver (stdlib-only; data-driven argv and `OMNI_T2V_*` parser). |
| `compare_videos.py` | Video PSNR/SSIM/temporal/flicker + NumPy HTK 64-mel STFT audio comparison + contact strip & audio plot PNGs. |
| `report.py` | Markdown report and `t2v-bench-ledger/1` recomputable number ledger generator. |
| `testdata/fake_nvidia_smi.py` | Stand-in `nvidia-smi` binary for tests. |
| `testdata/fake_t2v_runner.py` | Stand-in LiteRT T2V runner binary for tests (stdlib-only). |
| `*_test.py` (11 files) | Unit tests for every module (`protocol`, `timing`, `result`, `run`, `vram`, `make_ltx25_inputs`, `bench_ltx25_torch`, `bench_ltx25_litert`, `compare_videos`, `report`) plus `e2e_synthetic_test.py`. |

## Protocol

- **Schedule**: `num_warmup = 2`, `num_timed = 5` (7 clips per process, `batch = 1`, `cfg_scale = 1.0`). Clip `i` uses `seed = i`, `noise_slice = i`, and `prompt_index = i mod 4` from `prompts.txt`.
- **Profiles**:
  - `f121_512x768`: 121 frames, 512x768, 24 fps (`Tv = 6144`, `Ta = 126`) — formal primary.
  - `f25_512x768`: 25 frames, 512x768, 24 fps (`Tv = 1536`, `Ta = 26`) — formal secondary / smoke.
  - `f25_384x512`: 25 frames, 384x512, 24 fps (`Tv = 768`, `Ta = 26`) — optional small profile.
  - Custom profiles must satisfy `frames = 8k + 1 >= 9`, `height`/`width` positive multiples of 64, `fps > 0`, and `video_tokens != audio_tokens`.
- **Token counts**:
  - `video_tokens(p) = ((F - 1) // 8 + 1) * (H // 32) * (W // 32)` (`[1, Tv, 128]`).
  - `audio_tokens(p) = round((F / fps) * 25.0)` (`[1, Ta, 128]`).
- **Formal run criteria**: `pipeline == "one_stage"`, `steps == 8`, `cfg_scale == 1.0`, `batch == 1`, `num_warmup >= 2`, `num_timed >= 5`, `noise_contract == "canonical"`. Any deviation records a violation code and marks the run informal.
- **Target speedup band**: `below 2x` (`< 2.0`), `2x to 3x` (`2.0 <= ratio <= 3.0`), `above 3x` (`> 3.0`), evaluated on the unrounded end-to-end speedup ratio (`eager median / row median`), alongside `ms to reach 2x = max(0, row_ms - eager_ms / 2)`.
- **Repeatability**: repeat spread `(max / min - 1) * 100` over formal runs; spread `> 3.0 %` marks the row `UNSTABLE` and excludes it from the claim section.
- **Quality & parity thresholds**:
  - Video: `MISMATCH_SSIM = 0.30` (median SSIM `< 0.30` on a comparable pair marks the row `VIDEO MISMATCH` and omits speedups); `strict` requires median PSNR `>= 30.0` dB, median SSIM `>= 0.90`, min frame SSIM `>= 0.80`, median temporal SSIM `>= 0.80`; `identical` if every frame matches bit-for-bit; otherwise `loose`. Degenerate video: pixel std `< 2.0` or non-finite.
  - Audio: both drivers judge the quantized PCM16 samples of the written `audio.wav` (plus float finiteness on the PyTorch side): non-finite or strictly all-zero PCM16 audio (`peak <= 0.0`) fails the clip as degenerate (exit 5); quiet non-zero PCM16 audio with RMS below `SILENCE_DBFS = -60.0` sets `clips[i].quiet_audio = true` and records warning `QUIET_AUDIO` while allowing the formal run to succeed. `audio_parity_level` is `identical`, `strict` (`log_mel_mae_db <= 3.0` and `pearson_r >= 0.90`), or `loose`.

## Upstream LTX-2.5 mechanics (L1–L11)

Pinned to `Lightricks/LTX-2` commit `c3a7efb18256cba2d76cc32f5b47811d7c9ad642` (`ltx-core` / `ltx-pipelines` 1.6.3); `bench_ltx25_torch.py` verifies the sha256 of 9 upstream files before importing them (`--allow_unpinned_upstream` downgrades a mismatch to warning `UPSTREAM_UNPINNED`).

- **L1 Entry**: `DistilledPipeline` holds plain block attributes (`prompt_encoder`, `image_conditioner`, `stage`, `upsampler`, `video_decoder`, `audio_decoder`, `duration_predictor`) in `bfloat16`; `use_ancestral_sampler = detect_model_version(transformer) >= (2, 5)`.
- **L2 Default two-stage call**: `_prepare_run` -> `generate_uniform_chunks` (at `H/2 x W/2`) -> `denoise_chunks` (8 steps, `DISTILLED_SIGMAS`) -> `spatially_upsample_chunks` -> `denoise_chunks` (3 steps, `STAGE_2_DISTILLED_SIGMAS`) -> `decode_chunks` -> `pipeline_output_from_chunks`. `SimpleDenoiser`, CFG = 1 (one transformer pass per step, no negative prompt).
- **L3 Shapes & token layouts**: video latent `[1, 128, (F-1)//8+1, H/32, W/32]` patchified `b c f h w -> b (f h w) c` (`[1, Tv, 128]`); audio latent `[1, 8, round(F/fps*25), 16]` patchified `b c t m -> b t (c m)` (`[1, Ta, 128]`).
- **L4 Text encoder**: `PromptEncoder([prompt])` builds Gemma, encodes, frees it, then runs the embeddings processor to produce video and audio contexts.
- **L5 Start noise**: `GaussianNoiser(generator)` blends `lerp(latent.float(), noise.float(), noise_scale)` and applies the denoise mask (identity without image conditioning), video first then audio.
- **L6 Ancestral sampler**: `DISTILLED_SIGMAS = (1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0)` (8 steps). `EulerAncestralDiffusionStep` (`eta = 1.0`, `s_noise = 1.0`) executes in float32 per step (video then audio): terminal step sets `x = denoised`; non-terminal steps (`0..6`) compute `sigma_down`, `r = sigma_down / sigma`, `x' = r * x + (1 - r) * denoised`, `a_n = 1 - sigma_next`, `a_d = 1 - sigma_down`, `c = sqrt(max(0, sigma_next^2 - sigma_down^2 * a_n^2 / a_d^2))`, `x = (a_n / a_d) * x' + noise * c` with 7 fresh noise draws per modality.
- **L7 Two-stage only**: `VideoUpsampler` followed by 3 refinement steps on `STAGE_2_DISTILLED_SIGMAS = (0.909375, 0.725, 0.421875, 0.0)` with ancestral seed offset `20000`.
- **L8 Decode**: video decoder kind follows the VAE checkpoint (`conv` deterministic single-pass vs `diffusion` stochastic); audio decoder + vocoder outputs waveform and checkpoint `sampling_rate` (stereo, data-driven — e.g. 48 kHz with `VocoderWithBWE`).
- **L9 Per-clip lifecycle**: every block builds its model on entry (`gpu_model` / `streaming_model`) and disposes it on exit inside every clip.
- **L10 Memory options**: `OffloadMode.NONE|CPU|DISK` streams transformer/Gemma layers; quantization policies `fp8-cast` and `fp8-scaled-mm` (no INT8 policy exists in `ltx-core` at this commit).
- **L11 Environment**: requires `transformers>=5.8.0,<5.15`, `torch`, `torchaudio`, `torchvision`, `safetensors`, `accelerate`, `einops`, `numpy`, `scipy>=1.14`, `colour-science`, `av`, `pillow`, `openimageio`, `cloudpickle`, `tqdm`. Optional `natten` is not needed with the convolutional video VAE.

## Workload agreed across backends (Section 2)

- **Headline pipeline (`one_stage`)**: 8 distilled steps (`DISTILLED_SIGMAS`) at target resolution followed directly by convolutional video VAE + audio VAE/vocoder decode. `two_stage` (11 steps with spatial upsampler) is an optional non-formal extra row (`PIPELINE_NOT_ONE_STAGE`).
- **Convolutional bf16 Video VAE** on both sides so decode is deterministic.
- **Canonical noise contract** (`--noise canonical`): zero RNG draws during denoising so PyTorch and LiteRT clips are comparable frame-by-frame and sample-by-sample.

## Baseline on a 24 GB GPU (Section 3)

The bf16 transformer (~42 GB) and bf16 Gemma text encoder (~26 GB) cannot fit together on a 24 GB GPU (RTX 4090), and the bf16 transformer does not fit alone. `bench_ltx25_torch.py` exposes upstream's own quantization and offload controls without custom loaders:

| Flags | `config.mode` | Transformer | Text encoder | Role |
|---|---|---|---|---|
| `--quantization fp8-cast --offload none --text_encoder_offload cpu` | `eager_fp8` | bf16 checkpoint, FP8 weights resident on GPU, upcast per layer | bf16, CPU-streamed layer by layer | **Default formal 24 GB baseline** |
| `--quantization none --offload cpu --text_encoder_offload cpu` | `eager_stream` | bf16, CPU-streamed | bf16, CPU-streamed | 24 GB fallback if FP8 + activations OOM |
| `--quantization none --offload none --text_encoder_offload none` | `eager` | bf16 resident | bf16 resident | Reference on 48 GB+ GPUs |

Both PyTorch (L9) and LiteRT (sequential 24 GB stage swapping) load and free each stage inside every clip. `total_ms` measures full end-to-end per-clip latency including stage load and unload on both sides, while `exec_ms`, `load_ms`, and `unload_ms` are reported separately.

## Deviations from upstream `DistilledPipeline` (Section 4, E1–E6)

- **E1 Timing proxies**: pipeline block attributes are wrapped in `TimedCall`, `TimedIterator`, and `TimedStage` proxies delegating unknown attributes.
- **E2 Canonical noise**: under `--noise canonical`, `ltx_pipelines.distilled.GaussianNoiser` and `euler_ancestral_denoising_loop` are patched inside each clip (restored in `finally`) to supply canonical float32 init and step noise slices without altering sampler math. `--noise upstream` patches nothing.
- **E3 One-stage composition**: `one_stage` calls `_prepare_run` -> `generate_uniform_chunks` -> `denoise_chunks` -> `decode_chunks` -> `pipeline_output_from_chunks` directly at target resolution (guarded by the sha256 upstream pin).
- **E4 Independent text-encoder offload**: `pipeline.prompt_encoder` is rebuilt with `--text_encoder_offload` sharing the pipeline's `ModelRegistry`.
- **E5 Load/exec/unload split**: `gpu_model` and `streaming_model` in the 5 upstream block modules are wrapped inside each clip to record load end and unload start.
- **E6 Unmuxed clip outputs**: 8-bit RGB PNG frames and PCM16 WAV audio are converted (`postprocess_ms`) and written (`write_ms`) outside `total_ms`.

If a diffusion video VAE is detected via `is_diffusion_video_vae`, `config.noise_contract` becomes `canonical+vae-rng` with warning `DIFFUSION_VAE_NOISE_NOT_CANONICAL`.

## Canonical noise files and their use

`make_ltx25_inputs.py` writes a deterministic `t2v-inputs/1` directory per profile using `np.random.RandomState(seed).standard_normal(shape).astype('<f4')` in **token layout**:

| File | Dtype & Shape | Generator Seed | Use (clip `k`, `one_stage`) |
|---|---|---|---|
| `prompts.txt` | UTF-8 ASCII, 4 lines | Copy of package `prompts.txt` | Prompt `k mod 4` |
| `video_init_noise_f32.npy` | `<f4` `[K, Tv, 128]` | `RandomState(3000 + k)` | Video start noise (`GaussianNoiser`) |
| `audio_init_noise_f32.npy` | `<f4` `[K, Ta, 128]` | `RandomState(5000 + k)` | Audio start noise (`GaussianNoiser`) |
| `video_step_noise_f32.npy` | `<f4` `[K, 7, Tv, 128]` | `RandomState(7000 + 100*k + j)` | Video ancestral step `j = 0..6` |
| `audio_step_noise_f32.npy` | `<f4` `[K, 7, Ta, 128]` | `RandomState(8000 + 100*k + j)` | Audio ancestral step `j = 0..6` |
| `inputs_manifest.json` | `t2v-inputs/1` JSON | Deterministic `content_id` | Verified by both drivers before running |

## Runner timing contract (`OMNI_T2V_TIMING` v0)

The LiteRT runner emits one flushed stdout JSON line per clip prefixed by `OMNI_T2V_TIMING`, plus optional `OMNI_T2V_CONFIG {...}` and `OMNI_T2V_STAGE {...}` lines (stage events stored verbatim, capped at 1000):

- **Required v0 fields**: `schema_version` (`0`), `pipeline`, `width`, `height`, `num_frames`, `fps`, `audio_sample_rate` (data-driven positive integer, e.g. `48000`), `steps`, `seed` (`== clip index`), `init_ms`, `text_encode_ms`, `denoise_step_ms` (list of length `steps`), `denoise_ms`, `video_vae_decode_ms`, `audio_vae_decode_ms`, `total_ms`.
- **Optional parsed v0 fields**: `upscale_ms`, `stage1_load_ms`, `stage2_load_ms`, `stage3_load_ms`, `stage1_unload_ms`, `stage2_unload_ms`, `stage3_unload_ms`, `write_ms`, `peak_vram_mb`.
- **Extra fields**: any additional keys (such as `clip`, `model`, `backend`, `prompt_tokens`, `stage_loaded_bytes`, `peak_loaded_bytes`, `total_bundle_bytes`, `stage_peak_rss_mb`, `peak_rss_mb`, `stage_peak_vram_mb`) are preserved verbatim in `clips[i].extra`.
- **Semantics**: stage `*_ms` fields measure execution only; `total_ms` spans first stage load begin to last stage unload end, excluding `init_ms` and disk writes. Output files per clip `i`: `outputs/clip_<iii>/frame_00000.png` .. `frame_<F-1:05d>.png` (RGB) and `outputs/clip_<iii>/audio.wav` (PCM16, stereo or mono, rate matching `audio_sample_rate`).

## CLI synopses

```text
make_ltx25_inputs.py --out_dir DIR [--profile NAME | --frames F --size HxW [--fps 24]] [--k 8] [--overwrite]
make_ltx25_inputs.py --out_dir DIR --verify
make_ltx25_inputs.py --out_dir DIR --verify_regenerate

bench_ltx25_torch.py --ltx_dir DIR --transformer FILE --text_encoder PATH
  --video_vae FILE --audio_vae FILE [--spatial_upsampler FILE]
  --inputs_dir DIR --out_dir DIR [--pipeline {one_stage,two_stage}]
  [--quantization {fp8-cast,fp8-scaled-mm,none}] [--offload {none,cpu,disk}]
  [--text_encoder_offload {cpu,disk,none}] [--noise {canonical,upstream}]
  [--compile] [--allow_unpinned_upstream] [--num_warmup 2] [--num_timed 5]
  [--steps N] [--variant LABEL] [--env_name NAME] [--gpu_index 0]
  [--vram_interval_ms 100] [--strict_gpu_idle] [--force] [--dry_run]
  [--no_capture_console]

bench_ltx25_litert.py --runner BIN --model_path PATH --inputs_dir DIR
  --out_dir DIR --runner_cache_dir DIR --cache_state {cold,warm}
  [--model ltx-2.5-distilled] [--model_name ltx25] [--backend npu]
  [--litert_dispatch_lib_dir DIR] [--pipeline {one_stage,two_stage}]
  [--noise {canonical,upstream}] [--prompts FILE] [--runner_profile FILE]
  [--steps N] [--num_warmup 2] [--num_timed 5] [--variant LABEL]
  [--env_name NAME] [--timeout_s 7200] [--gpu_index 0]
  [--vram_interval_ms 100] [--strict_gpu_idle] [--force] [--dry_run]
  [--no_capture_console] [--label KEY=VAL]... [--child_env KEY=VAL]...
  [--runner_prefix ARG]... [--extra_runner_arg ARG]...

compare_videos.py --ref RUN_DIR --test RUN_DIR [--test RUN_DIR]...
  --out_dir DIR [--inputs_dir DIR] [--include_warmup]
  [--strip_frames 5] [--thumb 256]

report.py --results PATH... [--compare PATH...] --out report.md
  [--ledger report.json] [--include_informal]
  [--claim_text TEXT] [--claim_source TEXT]
```

## Lab command lines

Set `$R` as in "Running the files", `$LTX` to the pinned upstream checkout,
`$CKPT` to the local safetensors directory, `$BUNDLE` to the LiteRT model bundle
(a regular file or non-empty bundle directory), `$RUNNER` to the LiteRT T2V
runner binary, and `$OUT` to the benchmark runs root:

```bash
export PYTHONPATH="$R"
export PKG="$R/litert/vendors/nvidia/benchmark/video/ltx25"

# 1. Generate and verify canonical inputs (repeat for f25_512x768)
"$R/venv/bin/python" -B "$PKG/make_ltx25_inputs.py" \
  --out_dir "$OUT/inputs/f121_512x768" --profile f121_512x768
python3 -B "$PKG/make_ltx25_inputs.py" \
  --out_dir "$OUT/inputs/f121_512x768" --verify

# 2. PyTorch eager formal 24 GB baseline (run twice to measure repeat spread)
for r in 1 2; do
  "$R/py_ltx25/bin/python" -B "$PKG/bench_ltx25_torch.py" \
    --ltx_dir "$LTX" \
    --transformer "$CKPT/transformer.safetensors" \
    --text_encoder "$CKPT/text_encoder" \
    --video_vae "$CKPT/video_vae_conv.safetensors" \
    --audio_vae "$CKPT/audio_vae.safetensors" \
    --inputs_dir "$OUT/inputs/f121_512x768" \
    --out_dir "$OUT/runs/torch_eager_fp8_r${r}" \
    --env_name lab
done

# 3. LiteRT NVIDIA (TensorRT-RTX): cold then warm
python3 -B "$PKG/bench_ltx25_litert.py" \
  --runner "$RUNNER" \
  --model_path "$BUNDLE" \
  --litert_dispatch_lib_dir "$R/dispatch_lib" \
  --inputs_dir "$OUT/inputs/f121_512x768" \
  --out_dir "$OUT/runs/litert_cold" \
  --runner_cache_dir "$OUT/cache/ltx25_f121" \
  --cache_state cold \
  --env_name lab

python3 -B "$PKG/bench_ltx25_litert.py" \
  --runner "$RUNNER" \
  --model_path "$BUNDLE" \
  --litert_dispatch_lib_dir "$R/dispatch_lib" \
  --inputs_dir "$OUT/inputs/f121_512x768" \
  --out_dir "$OUT/runs/litert_warm" \
  --runner_cache_dir "$OUT/cache/ltx25_f121" \
  --cache_state warm \
  --env_name lab

# 4. Compare video + audio quality and generate strips/plots
"$R/venv/bin/python" -B "$PKG/compare_videos.py" \
  --ref "$OUT/runs/torch_eager_fp8_r2" \
  --test "$OUT/runs/litert_warm" \
  --inputs_dir "$OUT/inputs/f121_512x768" \
  --out_dir "$OUT/compare/f121_512x768"

# 5. Build Markdown report and verifiable number ledger
python3 -B "$PKG/report.py" \
  --results "$OUT/runs" \
  --compare "$OUT/compare/f121_512x768" \
  --out "$OUT/report.md"
```

## Exit codes

| Code | Meaning |
|---|---|
| `0` | Success (or `ALREADY_COMPLETE` / `--dry_run` / `--help`). |
| `1` | Unexpected internal error in a benchmark driver. |
| `2` | CLI usage error (invalid flag value, unknown `--runner_profile` placeholder, invalid combination). |
| `3` | Preflight / verification / comparability / I/O failure (missing or tampered input, unpinned upstream, incompatible runs, unreadable result/compare file, unwritable output). |
| `4` | Backend initialization failure (`bench_ltx25_torch.py` construction-time init error, or LiteRT runner failure before its first valid `OMNI_T2V_TIMING` line). |
| `5` | Generation failure (runtime error during clip generation — including clip-0 weight-load failures under upstream's L9 per-clip lifecycle, with upstream's error message in `result.json` — missing/invalid output PNG or WAV, mismatched frame shape or invalid audio sample rate/count, degenerate flat/non-finite video, all-zero/non-finite audio, or timeout after first valid timing line). |
