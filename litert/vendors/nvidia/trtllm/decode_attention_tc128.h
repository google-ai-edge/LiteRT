// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_DECODE_ATTENTION_TC128_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_DECODE_ATTENTION_TC128_H_

#include <stddef.h>
#include <stdint.h>

#include "driver_types.h"

// SM80+ m16n8k16 tensor-core streaming decode attention for wide-GQA depth-128
// FP16 KV caches:
//   q:    [1, heads, 16, 128] FP16 or BF16 (16-byte aligned)
//   k, v: [1, heads, seq, 128] FP16 (16-byte aligned)
//   mask: [1, 1, mask_rows, seq] bool (mask_rows in {1, 16}), or nullptr
//   out:  [1, heads, 16, 128] same type as q (16-byte aligned)
//
// Guarded to non-quantized, non-bias single-token decode (rows == 16, depth ==
// 128, mask_rows in {1, 16}). Controlled at runtime by the active GPU compute
// capability (>= SM80) and LITERT_NVIDIA_DECODE_ATTENTION_TC128=0 (kill
// switch).

extern "C" bool LiteRtNvidiaDecodeAttentionTc128Supports(int32_t heads,
                                                         int32_t rows,
                                                         int32_t mask_rows,
                                                         int32_t depth);

// Returns true when the kernel is enabled (LITERT_NVIDIA_DECODE_ATTENTION_TC128
// is not "0") and the current CUDA device has compute capability >= 8.0. Safe
// to call during CUDA stream capture (uses relaxed capture mode).
extern "C" bool LiteRtNvidiaDecodeAttentionTc128Available();

// Test/benchmark override for LITERT_NVIDIA_DECODE_ATTENTION_TC128:
// < 0 resets to the environment variable, 0 disables, > 0 forces enabled
// (still subject to the SM80+ device capability check).
extern "C" void LiteRtNvidiaSetDecodeAttentionTc128(int32_t enabled);

// Test/benchmark override for LITERT_NVIDIA_DECODE_ATTENTION_TC128_SPLITS:
// <= 0 resets to the environment variable / default, > 0 sets the split count
// (clamped to [1, max_splits(heads, seq)] so workspace bounds are preserved).
extern "C" void LiteRtNvidiaSetDecodeAttentionTc128Splits(int32_t splits);

// Test/benchmark override for
// LITERT_NVIDIA_DECODE_ATTENTION_TC128_HIGH_PRECISION: < 0 resets to the
// environment variable (default true: dual-half probabilities + exact expf),
// 0 uses single-half probabilities + __expf, > 0 forces high precision.
extern "C" void LiteRtNvidiaSetDecodeAttentionTc128HighPrecision(
    int32_t enabled);

extern "C" size_t LiteRtNvidiaDecodeAttentionTc128WorkspaceBytes(
    int32_t heads, int32_t rows, int32_t mask_rows, int32_t seq, int32_t depth);

extern "C" cudaError_t LiteRtNvidiaLaunchDecodeAttentionTc128(
    const void* q, bool q_bf16, const void* k, const void* v, const bool* mask,
    int32_t mask_rows, int32_t heads, int32_t rows, int32_t seq, int32_t depth,
    float fill, void* out, void* workspace, cudaStream_t stream);

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_DECODE_ATTENTION_TC128_H_
