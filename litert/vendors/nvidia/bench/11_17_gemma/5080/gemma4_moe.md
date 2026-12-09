# Gemma 4 26B-A4B

NVIDIA GeForce RTX 5080, native Windows x64. Builds: LiteRT/LiteRT-LM
1f3efe0c9-75242f52, llama.cpp v1.0.0 b1b770d90. Measured 2026-11-17; 39 runs.
Columns and their method: README.md.

## 1. Decode, prefill and memory

### 1.1 Decode speed by input workload

| Input workload | TensorRT-RTX (tokens/s) | llama.cpp (tokens/s) | Speedup |
| --- | --- | --- | --- |
| 1k | 226.3 | 217.3 | 1.04x |
| 8k | 215.7 | 206.6 | 1.04x |
| 16k | 205.4 | 198.9 | 1.03x |
| 30k | 192.5 | 186.0 | 1.03x |
| 128k | 56.1 | — | — |
| 256k | 26.4 | — | — |

### 1.2 Prefill speed by input workload

| Input workload | TensorRT-RTX (tokens/s) | llama.cpp (tokens/s) | Speedup |
| --- | --- | --- | --- |
| 1k | 11,617 | 9,682 | 1.20x |
| 8k | 11,878 | 8,709 | 1.36x |
| 16k | 11,031 | 8,184 | 1.35x |
| 30k | 9,748 | 7,244 | 1.35x |
| 128k | 1,578 | — | — |
| 256k | 683 | — | — |

### 1.3 Memory by input workload

| Input workload | TensorRT-RTX GPU (GiB) | llama.cpp GPU (GiB) | GPU reduction | TensorRT-RTX CPU peak working set (GiB) | llama.cpp CPU peak working set (GiB) |
| --- | --- | --- | --- | --- | --- |
| 1k | 14.34 | 14.75 | 2.8% | 0.89 | 1.09 |
| 8k | 14.48 | 14.94 | 3.0% | 0.91 | 1.09 |
| 16k | 14.65 | 15.10 | 3.0% | 0.91 | 1.10 |
| 30k | 14.94 | 15.39 | 2.9% | 0.93 | 1.12 |
| 128k | 13.81 | — | — | 4.16 | — |
| 256k | 11.40 | — | — | 9.34 | — |

## 2. MTP: decode speed and draft acceptance

| Input workload | Runtime | Plain (tokens/s) | MTP (tokens/s) | MTP speedup | Draft acceptance |
| --- | --- | --- | --- | --- | --- |
| 1k | TensorRT-RTX | 228 | 366 | 1.61x | 68% |
| 1k | llama.cpp | 200 | 316 | 1.58x | 82% |
| 8k | TensorRT-RTX | 217 | 220 | 1.02x | 33% |
| 8k | llama.cpp | 189 | 230 | 1.22x | 55% |
| 16k | TensorRT-RTX | 208 | 243 | 1.17x | 42% |
| 16k | llama.cpp | 180 | 222 | 1.23x | 54% |
| 30k | TensorRT-RTX | 195 | 278 | 1.43x | 60% |
| 30k | llama.cpp | 169 | 197 | 1.17x | 52% |

## 3. Start-up time

| Model / cache state | Compiler phase (s) | Engine builds (s) | Init executor (s) | Whole process (s) |
| --- | --- | --- | --- | --- |
| 26B-A4B cold | 6.3 | 4.4 | 10.6 | 12.2 |
| 26B-A4B warm | Skipped | Skipped | 2.6 | 12.7 |
