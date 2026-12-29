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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_WIDE_RESIDUAL_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_WIDE_RESIDUAL_H_

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "cuda_runtime_api.h"

// A residual of C streams of D values a row, `streams` [rows][C][D], and its
// two composites, a kernel each:
//
// odml.wide_residual_read: the weighted sum of a row's streams, rms-normed:
//   acc[d] = sum over s of read_w[s] * streams[row][s][d]
//   out[row][d] = acc[d] * rsqrt(mean(acc^2 over d) + eps) * norm_w[d]
//
// odml.wide_residual_write: every stream keeps a share of itself and takes a
// share of the row's update [rows][D]:
//   streams_out[row][s][d] =
//       streams[row][s][d] * ret_w[s] + update[row][d] * write_w[s]
//
// The stored values are rounded to nearest even to their type; float16
// saturates at +-65500 first.
enum LiteRtNvidiaWideResidualType : int32_t {
  kLiteRtNvidiaWideResidualFloat32 = 0,
  kLiteRtNvidiaWideResidualFloat16 = 1,
  kLiteRtNvidiaWideResidualBFloat16 = 2,
};

struct LiteRtNvidiaWideResidualParams {
  int32_t rows;
  int32_t streams;   // C: 1 to 8
  int32_t dim;       // D: a multiple of 4, 4 to 65536
  int32_t act_type;  // of streams, update and the output
  float eps;         // read only
  float w0[8];       // read: read_w; write: ret_w
  float w1[8];       // write: write_w
};

// Host arithmetic: needs no CUDA library.
inline bool LiteRtNvidiaWideResidualSupports(
    const LiteRtNvidiaWideResidualParams* p) {
  if (p == nullptr) return false;
  if (p->rows < 1 || p->streams < 1 || p->streams > 8) return false;
  if (p->dim < 4 || p->dim > 65536 || p->dim % 4 != 0) return false;
  if (p->act_type != kLiteRtNvidiaWideResidualFloat32 &&
      p->act_type != kLiteRtNvidiaWideResidualFloat16 &&
      p->act_type != kLiteRtNvidiaWideResidualBFloat16) {
    return false;
  }
  if (!std::isfinite(p->eps) || p->eps < 0.0f) return false;
  for (int32_t s = 0; s < p->streams; ++s) {
    if (!std::isfinite(p->w0[s]) || !std::isfinite(p->w1[s])) return false;
  }
  // The write's grid: a block per 256 chunks of 4 values.
  return static_cast<int64_t>(p->rows) * (p->dim / 4) <=
         static_cast<int64_t>(INT32_MAX) * 256;
}

// One kernel each. cudaErrorInvalidValue for unsupported params or a null
// pointer. `norm_w` is [D] FP32.
extern "C" cudaError_t LiteRtNvidiaLaunchWideResidualRead(
    const LiteRtNvidiaWideResidualParams* p, const void* streams,
    const float* norm_w, void* out, cudaStream_t stream);

// `streams_out` may be `streams` (an in-place update).
extern "C" cudaError_t LiteRtNvidiaLaunchWideResidualWrite(
    const LiteRtNvidiaWideResidualParams* p, const void* streams,
    const void* update, void* streams_out, cudaStream_t stream);

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_WIDE_RESIDUAL_H_
