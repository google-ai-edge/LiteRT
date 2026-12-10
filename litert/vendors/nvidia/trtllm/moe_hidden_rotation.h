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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_HIDDEN_ROTATION_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_HIDDEN_ROTATION_H_

#include <cstdint>

#include "cuda_runtime_api.h"

// Element type of the in-place MoE hidden buffer rotated by
// LiteRtNvidiaLaunchMoeHiddenRotation.
enum LiteRtNvidiaMoeHiddenType : int32_t {
  kLiteRtNvidiaMoeHiddenFp32 = 0,
  kLiteRtNvidiaMoeHiddenBf16 = 1,
};

// Maximum block size d or block count m = hidden_dim / d supported by the
// in-place shared-memory Kronecker rotation kernels.
constexpr int32_t kLiteRtNvidiaMoeHiddenRotationMaxDim = 4096;

// The largest hidden_dim whose two stages LiteRtNvidiaLaunchMoeHiddenRotation
// runs in one launch: a row and its stage-1 result, 8 * hidden_dim bytes of
// shared memory, within 44 KiB.
constexpr int32_t kLiteRtNvidiaMoeHiddenRotationFusedMaxDim = 5632;

// Whether LiteRtNvidiaLaunchMoeHiddenRotation supports `hidden_dim` factored as
// `m = hidden_dim / d` blocks of size `d`: d >= 1, hidden_dim > 0,
// hidden_dim % d == 0, d <= 4096, and m <= 4096.
extern "C" bool LiteRtNvidiaMoeHiddenRotationSupports(int32_t hidden_dim,
                                                      int32_t d);

// Rotates `rows` rows of `hidden` [rows, hidden_dim] in place, interpreting
// each row as `m = hidden_dim / d` contiguous blocks of `d` values:
//   stage 1 (q2):      y[b][o] = sum_{i=0..d-1} x[b][i] * q2[o * d + i]
//   stage 2 (q1 only): z[o][j] = sum_{k=0..m-1} q1[o * m + k] * y[k][j]
// `q2` [d, d] and optional `q1` [m, m] are FP32 row-major matrices as stored in
// the model; `q1` may be null to apply only stage 1. Accumulations use FP32
// fmaf in ascending index order.
//
// Two stages over a row of up to kLiteRtNvidiaMoeHiddenRotationFusedMaxDim
// values run in one launch with the stage-1 result kept in FP32
// (LiteRtNvidiaMoeHiddenRotationFused): a kLiteRtNvidiaMoeHiddenBf16 row is
// rounded to nearest even BF16 once, after stage 2. Otherwise each stage is a
// launch that rounds a kLiteRtNvidiaMoeHiddenBf16 row. An FP32 row gets the
// same bits either way.
extern "C" cudaError_t LiteRtNvidiaLaunchMoeHiddenRotation(
    void* hidden, int32_t type, int32_t rows, int32_t hidden_dim, int32_t d,
    const float* q2, const float* q1, cudaStream_t stream);

// Whether two stages run in one launch where the row fits: on unless
// LITERT_NVIDIA_MOE_ROTATION_FUSED is 0 in the environment (read once) or a
// test overrides it.
extern "C" bool LiteRtNvidiaMoeHiddenRotationFused(void);

// Overrides LITERT_NVIDIA_MOE_ROTATION_FUSED for tests: 0 forces one launch
// per stage, > 0 the single launch where the row fits, < 0 restores the
// environment variable (default on).
extern "C" void LiteRtNvidiaSetMoeHiddenRotationFusedForTest(int32_t mode);

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_HIDDEN_ROTATION_H_
