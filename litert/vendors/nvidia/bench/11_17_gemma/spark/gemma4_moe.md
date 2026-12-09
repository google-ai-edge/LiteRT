# Gemma 4 26B-A4B

NVIDIA RTX Spark N1X, native Windows ARM64. Builds: LiteRT/LiteRT-LM
13a612c9c-68fa439d, llama.cpp v1.0.0 b1b770d90. Measured 2026-11-17; 49 runs.
Columns and their method: README.md.

## 1. Decode, prefill and memory

### 1.1 Decode speed by input workload

| Input workload | TensorRT-RTX (tokens/s) | llama.cpp (tokens/s) | Speedup |
| --- | --- | --- | --- |
| 1k | 92.5 | 87.4 | 1.06x |
| 8k | 87.1 | 83.1 | 1.05x |
| 16k | 81.6 | 78.9 | 1.03x |
| 30k | 74.9 | 71.8 | 1.04x |
| 128k | 47.9 | 46.2 | 1.04x |
| 256k | 32.6 | 32.2 | 1.01x |

### 1.2 Prefill speed by input workload

| Input workload | TensorRT-RTX (tokens/s) | llama.cpp (tokens/s) | Speedup |
| --- | --- | --- | --- |
| 1k | 4,898 | 3,711 | 1.32x |
| 8k | 5,111 | 3,474 | 1.47x |
| 16k | 4,548 | 3,209 | 1.42x |
| 30k | 4,128 | 2,813 | 1.47x |
| 128k | 1,970 | 1,664 | 1.18x |
| 256k | 1,301 | 1,114 | 1.17x |

### 1.3 Memory by input workload

| Input workload | TensorRT-RTX GPU (GiB) | llama.cpp GPU (GiB) | GPU reduction | TensorRT-RTX CPU peak working set (GiB) | llama.cpp CPU peak working set (GiB) |
| --- | --- | --- | --- | --- | --- |
| 1k | 15.78 | 16.09 | 1.9% | 0.92 | 0.76 |
| 8k | 15.92 | 16.27 | 2.1% | 0.84 | 0.76 |
| 16k | 16.09 | 16.43 | 2.1% | 0.81 | 0.76 |
| 30k | 16.29 | 16.72 | 2.6% | 0.71 | 0.76 |
| 128k | 18.27 | 18.67 | 2.1% | 0.93 | 0.82 |
| 256k | 20.99 | 21.26 | 1.3% | 0.84 | 0.90 |

## 2. MTP: decode speed and draft acceptance

| Input workload | Runtime | Plain (tokens/s) | MTP (tokens/s) | MTP speedup | Draft acceptance |
| --- | --- | --- | --- | --- | --- |
| 1k | TensorRT-RTX | 93 | 146 | 1.58x | 68% |
| 1k | llama.cpp | 83 | 122 | 1.46x | 77% |
| 8k | TensorRT-RTX | 87 | 109 | 1.25x | 47% |
| 8k | llama.cpp | 77 | 92 | 1.18x | 53% |
| 16k | TensorRT-RTX | 81 | 110 | 1.36x | 54% |
| 16k | llama.cpp | 73 | 86 | 1.18x | 52% |
| 30k | TensorRT-RTX | 76 | 96 | 1.27x | 52% |
| 30k | llama.cpp | 68 | 81 | 1.20x | 54% |
| 128k | TensorRT-RTX | 48 | 56 | 1.17x | 50% |
| 128k | llama.cpp | 45 | 57 | 1.28x | 57% |
| 256k | TensorRT-RTX | 33 | 33 | 1.02x | 41% |
| 256k | llama.cpp | 31 | 39 | 1.24x | 51% |

## 3. Start-up time

| Model / cache state | Compiler phase (s) | Engine builds (s) | Init executor (s) |
| --- | --- | --- | --- |
| 26B-A4B cold | 6.8 | 4.6 | 11.4 |
| 26B-A4B warm | Skipped | Skipped | 3.0 |
