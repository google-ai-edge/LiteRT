# Agent Instructions for the LiteRT Tensor API

<!-- disableFinding(LINE_OVER_80) -->

This directory contains the C++ **LiteRT Tensor API**: a lightweight, backend-agnostic graph construction and execution framework for on-device generative AI and ML models across XNNPACK (CPU), YNNPACK (CPU), ML Drift (OpenCL/Metal/WebGPU GPU), TFLite FlatBuffer export, and multi-backend `ModelChain` runners.

## 1. Repository Layout

| Path | Purpose |
|---|---|
| `tensor.h`, `arithmetic.h`, `datatypes.h`, `buffer.h` | Core Tensor API graph primitives (`TensorHandle`, `Shape`, `Type`, `Quantization`, lazy/owning `Buffer`, arithmetic ops). |
| `examples/ops/transformer/` | Tier-1 reusable transformer building blocks (`RmsNorm`, `RoPE`, `ScaledDotProductAttention`, `GatedMlp`, etc.) templated on backend mixins. |
| `examples/utils/`, `utils/` | Checkpoint/config helpers (`SafetensorLoader`, `LazyTensorMapping`, `TensorLoadingHooks`, `minijson`) and shared parallel row-loop utilities (`utils/parallel.h`). |
| `examples/gguf/` | GGUF parser and loader (`GgufParser`, `GgufLoader`) with lazy mmap-backed matrix materialization (`SetLazyQuantizedMatrices`) and lossless multi-format unpacking (`Q4_0`, `Q4_1`, `Q8_0`, `Q2_K`–`Q6_K`, `Q5_0`/`Q5_1`, `IQ4_NL`/`IQ4_XS`, `SetNativeSubblockQuantization`). |
| `backends/xnnpack/`, `runners/xnnpack/` | Direct XNNPACK CPU backend and model runner (`XnnpackModelRunner`, `qd8-f32-qc8w`/`qb4w` GEMMs, `.xnwc` packed weight cache). |
| `backends/ynnpack/`, `runners/ynnpack/` | Direct YNNPACK CPU backend and model runner (`YnnpackRunner`, native `Type::kI2`/`kI4`/`kI8` affine & sub-block `block_size = 16, 32` quantization, row-only gather, composite transformer lowerings, worker-thread keep-alive). |
| `backends/ml_drift/`, `runners/ml_drift/` | Direct ML Drift GPU backend and compiled OpenCL & Apple Metal model runners (`CompiledMlDriftModelRunner`, `MlDriftClBackend`, `MlDriftMetalBackend`, `CompiledMlDriftMetalModelRunner`, native `Q4_0`/`Q4_1`/`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0` GPU weight lowering and persistent weight cache). |
| `backends/tflite/`, `runners/model_chain.h` | `.tflite` FlatBuffer serializer (`ModelFactory`), and `ModelChain` for running several models as one pipeline. |
| `examples/gemma3/`, `examples/gemma4/` | Standalone reference Gemma 3 and Gemma 4 C++ graphs and runtimes. |
| `models/common/` | Model-agnostic bring-up scaffold: checkpoint weight hooks & lazy load-time quantization (`weight_hooks`), declarative `WeightMap` (`SyntheticLazyBuffer`), `HfConfigReader`, standalone `.gguf` config/tokenizer/chat metadata synthesis (`gguf_metadata`), `DecoderLayout` / `BuildDecoderForwardGraph` / `RuntimeBackend` (supporting dual local/global RoPE, sliding-window KV ring buffers, KV-shared layers, and per-layer inputs), reusable composite blocks (`transformer_blocks.h`: `GqaAttention`, `GatedMlp`, `SparseMoeGatedMlp`, `PerLayerInputPrep`), `TextDecoderRuntime<ModelTraits>`, `XnnpackRuntimeBackend`, `YnnpackRuntimeBackend`, `MlDriftRuntimeBackend` (OpenCL & Metal), `TensorApiDecoder` / `DecoderRegistry` (LiteRT-LM `tensor_api_cpu`/`tensor_api_gpu` integration), and shared `TYPED_TEST_P` suites in `common/testing/`. |
| `models/<family>/` | End-to-end model packages built on `models/common/`: `models/gemma4/` (`E2B`, `E4B`, `26B-A4B` MoE, `31B`), `models/qwen3/` (dense `0.6B`, `1.7B`, `4B`, `8B`), `models/qwen3_5/` (`0.8B`–`27B` hybrid GatedDeltaNet + GQA and dense presets), and `models/lfm2/` (`LFM2` & `LFM2-MoE`). |

## 2. Adding a Model

Follow [`ADDING_A_MODEL.md`](ADDING_A_MODEL.md). It covers the files to write, how to compare the result with the original Hugging Face model, and the tests to add. Use `models/qwen3/` as the template.

- Build on the shared blocks in `models/common/` before writing new ones.
- Match the original model in FP32 before quantizing or tuning.
- Never loosen a tolerance or change a reference output to make a check pass.

## 3. Build and Test

In the public LiteRT repository, run from the repository root:

```bash
bazel build -c opt //tensor/models/qwen3:qwen3_main
bazel test -c opt //tensor/models/qwen3:qwen3_config_test //tensor/models/qwen3:qwen3_runtime_test
```

- Do not check in large `.safetensors` or `.gguf` files. Tests use synthetic weights (`WeightMap::SyntheticWeights`, `CreateSynthetic`) and small reference files in `testdata/`.
- If your checkout has `_agents/rules/`, follow those rules too. They replace the commands in this section.
