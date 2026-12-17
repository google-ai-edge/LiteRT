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
//
// The one launch has two kernels with the same sums, hence the same bits
// (LiteRtNvidiaMoeHiddenRotationStaged): the staged one, where d and m are
// multiples of 4, `hidden` is aligned to four of its values and `q2` and `q1`
// to 16 bytes, and the row fits its shared memory
// (LiteRtNvidiaMoeHiddenRotationStagedPlan), and the one-output-a-thread one
// otherwise.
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

// Whether the one launch takes the staged kernel where it can: on unless
// LITERT_NVIDIA_MOE_ROTATION_STAGED is 0 in the environment (read once) or a
// test overrides it. The staged kernel reads the rotation matrices four
// values at a time, a load shared by a warp, where the other reads one value
// a product, every thread a different row.
extern "C" bool LiteRtNvidiaMoeHiddenRotationStaged(void);

// Overrides LITERT_NVIDIA_MOE_ROTATION_STAGED for tests: 0 keeps the
// one-output-a-thread kernel, > 0 takes the staged kernel where it can, < 0
// restores the environment variable (default on).
extern "C" void LiteRtNvidiaSetMoeHiddenRotationStagedForTest(int32_t mode);

// What the staged kernel keeps in shared memory, bits of
// LiteRtNvidiaMoeHiddenRotationStagedPlan.
enum LiteRtNvidiaMoeHiddenRotationStagedBits : int32_t {
  // The row and its stage-1 result: the kernel takes the shape.
  kLiteRtNvidiaMoeHiddenRotationStagedRows = 1,
  // `q2`, and `q1` (only with `q2`); a matrix that does not fit is read from
  // global memory.
  kLiteRtNvidiaMoeHiddenRotationStagedQ2 = 2,
  kLiteRtNvidiaMoeHiddenRotationStagedQ1 = 4,
};

// How the staged kernel takes two stages over rows of `hidden_dim` values in
// blocks of `d`: 0 where it does not (d or m = hidden_dim / d not a multiple
// of 4, a row wider than kLiteRtNvidiaMoeHiddenRotationFusedMaxDim, or one
// whose padded copies exceed the kernel's shared memory), else
// LiteRtNvidiaMoeHiddenRotationStagedBits. A function of the shape alone: the
// switch and the buffers' alignment also decide a launch.
extern "C" int32_t LiteRtNvidiaMoeHiddenRotationStagedPlan(int32_t hidden_dim,
                                                           int32_t d);

// Whether LiteRtNvidiaLaunchMoeHiddenRotationScaled takes the shape: the
// staged kernel's (d and hidden_dim / d multiples of 4, the row within its
// shared memory) and hidden_dim a multiple of 64.
extern "C" bool LiteRtNvidiaMoeHiddenRotationScaledSupports(int32_t hidden_dim,
                                                            int32_t d);

// Both stages over `rows` BF16 rows of `hidden`, which is not written, each
// rotated row then scaled as the grouped GEMM's pre-pass scales a row: the
// bits LiteRtNvidiaLaunchMoeHiddenRotation(kLiteRtNvidiaMoeHiddenBf16) and
// LiteRtNvidiaLaunchGemmScaleSourceRowsNormed(hidden, rows, hidden_dim,
// nullptr, 0, 1, row_scale, scaled) leave in `row_scale` (rows floats) and
// `scaled` (rows rounded up to 128, times hidden_dim, FP16; rows past `rows`
// are not written). cudaErrorNotSupported, with nothing launched, for a shape
// it does not take, a null q1, hidden not aligned to 8 bytes, q2 / q1 /
// scaled not aligned to 16, or with LITERT_NVIDIA_MOE_ROTATION_FUSED or
// LITERT_NVIDIA_MOE_ROTATION_STAGED off (the two launches then round
// differently, and the caller runs them).
extern "C" cudaError_t LiteRtNvidiaLaunchMoeHiddenRotationScaled(
    const void* hidden, int32_t rows, int32_t hidden_dim, int32_t d,
    const float* q2, const float* q1, float* row_scale, void* scaled,
    cudaStream_t stream);

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_HIDDEN_ROTATION_H_
