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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_GDP3_BLOCK_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_GDP3_BLOCK_H_

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "cuda_runtime_api.h"

// odml.gdp3_block: a gated delta-product layer from the output of its short
// convolution to the input of its output projection, over the rows of a
// prefill chunk or a decode step. Every token applies R rank-1 updates to the
// state of each of its H heads (Dk keys, Dv values):
//   conv_out [B][T][H * (Dk + R * (Dk + Dv))]  q of every head, then k of
//            every head of update 0, of update 1, ..., then v likewise
//   alpha    [B][T][H]          the raw decay gate
//   beta     [B][T][R * H]      the raw write gates, update after update
//   z_gate   [B][T][H * Dv]     the raw output gate
//   a_neg_exp, dt_bias [H], o_norm [H * Dv]    FP32
//   state    [B][H][Dv][Dk]     FP32: a row per value, a column per key
//   valid_len, or none: one INT32 shared by the batch
// and, with softplus(x) = x > 20 ? x : log1p(exp(x)),
// sigmoid(x) = 1 / (1 + exp(-clamp(x, -80, 80))) and silu(x) = x * sigmoid(x),
// for the rows t < active (active = clamp(valid_len, 0, T), T without one):
//   g      = a_neg_exp * softplus(alpha + dt_bias),
//            clamped to [decay_min, 0] when decay_min < 0
//   decay0 = exp(clamp(g, -80, 0)), at least decay_min when decay_min > 0
//   for r in [0, R):
//     k = k_r * rsqrt(sum(k_r^2) + l2_eps),  d = r == 0 ? decay0 : 1
//     S = d * S + outer((v_r - d * S k) * sigmoid(beta_r), k)
//   q   = q * rsqrt(sum(q^2) + l2_eps) / sqrt(Dk)
//   y   = (S q) * silu(z_gate)
//   out = y * rsqrt(mean(y^2 over the head's Dv values) + rms_eps) * o_norm
//                                              [B][T][H * Dv]
// The rows from `active` on output zero and leave the state alone. `out` is
// rounded to nearest even to its type; float16 saturates at +-65500 first.
enum LiteRtNvidiaGdp3Type : int32_t {
  kLiteRtNvidiaGdp3Float32 = 0,
  kLiteRtNvidiaGdp3Float16 = 1,
  kLiteRtNvidiaGdp3BFloat16 = 2,
};

struct LiteRtNvidiaGdp3Params {
  int32_t batch;
  int32_t tokens;
  int32_t heads;        // 1 to 65535
  int32_t key_dim;      // per head: 64, 128 or 256
  int32_t value_dim;    // per head: 32, 64 or 128
  int32_t householder;  // the updates of a token: 1 to 8
  int32_t act_type;     // of conv_out, alpha, beta, z_gate and out
  float l2_eps;         // of the l2 norms of q and k
  float rms_eps;        // of the output's rms norm
  float decay_min;      // 0: none; see above
};

// Host arithmetic: needs no CUDA library.
inline bool LiteRtNvidiaGdp3Supports(const LiteRtNvidiaGdp3Params* p) {
  if (p == nullptr) return false;
  if (p->batch < 1 || p->batch > 65535 || p->tokens < 1) return false;
  if (p->heads < 1 || p->heads > 65535) return false;
  if (p->key_dim != 64 && p->key_dim != 128 && p->key_dim != 256) return false;
  if (p->value_dim != 32 && p->value_dim != 64 && p->value_dim != 128) {
    return false;
  }
  if (p->householder < 1 || p->householder > 8) return false;
  if (p->act_type != kLiteRtNvidiaGdp3Float32 &&
      p->act_type != kLiteRtNvidiaGdp3Float16 &&
      p->act_type != kLiteRtNvidiaGdp3BFloat16) {
    return false;
  }
  return std::isfinite(p->l2_eps) && p->l2_eps >= 0.0f &&
         std::isfinite(p->rms_eps) && p->rms_eps >= 0.0f &&
         std::isfinite(p->decay_min);
}

// The bytes of workspace a launch needs: none.
inline size_t LiteRtNvidiaGdp3WorkspaceBytes(const LiteRtNvidiaGdp3Params* p) {
  static_cast<void>(p);
  return 0;
}

// One kernel. `valid_len` is a device pointer the kernel reads, or null
// (every row counts). `new_state` may be `state` (an in-place update).
// cudaErrorInvalidValue for unsupported params or a null required pointer.
extern "C" cudaError_t LiteRtNvidiaLaunchGdp3Block(
    const LiteRtNvidiaGdp3Params* p, const void* conv_out, const void* alpha,
    const void* beta, const void* z_gate, const float* a_neg_exp,
    const float* dt_bias, const float* o_norm, const float* state,
    const int32_t* valid_len, void* out, float* new_state, cudaStream_t stream);

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_GDP3_BLOCK_H_
