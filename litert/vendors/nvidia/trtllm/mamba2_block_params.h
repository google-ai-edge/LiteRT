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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MAMBA2_BLOCK_PARAMS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MAMBA2_BLOCK_PARAMS_H_

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

// Mamba-2 between the two projections. T rows, H heads of P channels,
// N state values per channel. G groups share B and C across H/G heads.
// I = H*P, C = I + 2*G*N, W = I + C + H. All layouts are row-major.
struct LiteRtNvidiaMamba2BlockShape {
  int32_t rows;        // T
  int32_t heads;       // H
  int32_t head_dim;    // P
  int32_t state_size;  // N
  int32_t groups;      // G
  int32_t norm_groups;
  int32_t conv_kernel;  // K
  int32_t flags;
  float eps;
  float dt_min;
  float dt_max;
  float softplus_threshold;
};

enum LiteRtNvidiaMamba2Flags : int32_t {
  kLiteRtNvidiaMamba2HasValid = 1,
  kLiteRtNvidiaMamba2ClampMin = 2,
  kLiteRtNvidiaMamba2ClampMax = 4,
};

struct LiteRtNvidiaMamba2BlockWeights {
  const float* conv_weight;  // [K,C], oldest tap first
  const float* conv_bias;    // [C], zeros for a bias-free convolution
  const float* dt_bias;      // [H]
  const float* a;            // [H], already -exp(A_log)
  const float* d;            // [H]
  const float* norm_weight;  // [I]
};

// Each state input and its corresponding output may be identical or disjoint.
// All other buffers are disjoint. Type 0 is FP32 and type 1 is BF16.
struct LiteRtNvidiaMamba2BlockArgs {
  const void* projected;  // [T,W]: gate | raw x,B,C | dt
  int32_t projected_type;
  const float* valid;  // binary [T] if HasValid, nullptr otherwise
  const float* conv_state_in;  // [K-1,C], unactivated projection rows
  float* conv_state_out;
  const float* ssm_state_in;  // [H,P,N]
  float* ssm_state_out;
  void* output;  // [T,I]
  int32_t output_type;
  void* workspace;  // WorkspaceBytes bytes, aligned for float
};

// One thread per 16 state values, one block per head. Limit all flat tensor
// indices to signed 32 bits, including the packed projection rows. Check the
// independent dimensions before multiplying, even for untrusted shapes.
extern "C" inline bool LiteRtNvidiaMamba2BlockSupports(
    const LiteRtNvidiaMamba2BlockShape* s) {
  if (s == nullptr || s->rows < 1 || s->rows > 4096 || s->heads < 1 ||
      s->heads > 1024 || s->head_dim < 1 || s->head_dim > 128 ||
      (s->state_size != 16 && s->state_size != 32 && s->state_size != 64 &&
       s->state_size != 128) ||
      s->groups < 1 || s->heads % s->groups != 0 || s->norm_groups < 1 ||
      s->conv_kernel < 2 || s->conv_kernel > 8 || (s->flags & ~7) != 0 ||
      !std::isfinite(s->eps) || s->eps <= 0 ||
      !std::isfinite(s->softplus_threshold) || s->softplus_threshold <= 0) {
    return false;
  }
  const bool lower = s->flags & kLiteRtNvidiaMamba2ClampMin;
  const bool upper = s->flags & kLiteRtNvidiaMamba2ClampMax;
  if ((lower && (!std::isfinite(s->dt_min) || s->dt_min < 0)) ||
      (upper && (!std::isfinite(s->dt_max) || s->dt_max < 0)) ||
      (lower && upper && s->dt_min > s->dt_max)) {
    return false;
  }
  const int inner = s->heads * s->head_dim;
  const int channels = inner + 2 * s->groups * s->state_size;
  constexpr int kMax = std::numeric_limits<int32_t>::max();
  return inner % s->norm_groups == 0 &&
         s->rows <= kMax / (inner + channels + s->heads);
}

// TensorRT may place the workspace at a 128-byte offset within an arena.
// All four arrays use scalar float accesses and whole-float offsets. Use the
// supplied base as-is; rounding it up could run past the end of the allocation.
inline bool LiteRtNvidiaMamba2BlockWorkspaceAligned(const void* workspace) {
  return workspace &&
         reinterpret_cast<uintptr_t>(workspace) % alignof(float) == 0;
}

// Consecutive FP32 arrays: activated convolution [T,C], dt [T,H], decay
// [T,H], gated scan result [T,I]. Only the total size needs rounding.
extern "C" inline size_t LiteRtNvidiaMamba2BlockWorkspaceBytes(
    const LiteRtNvidiaMamba2BlockShape* s) {
  if (!LiteRtNvidiaMamba2BlockSupports(s)) return 0;
  const size_t inner = s->heads * s->head_dim;
  const size_t channels = inner + 2 * s->groups * s->state_size;
  const size_t stride = channels + 2 * s->heads + inner;
  if (stride > (std::numeric_limits<size_t>::max() - 255) / sizeof(float) /
                   s->rows) {
    return 0;
  }
  return (s->rows * stride * sizeof(float) + 255) & ~size_t{255};
}

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MAMBA2_BLOCK_PARAMS_H_
