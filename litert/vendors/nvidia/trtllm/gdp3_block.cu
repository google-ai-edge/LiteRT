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

#include "litert/vendors/nvidia/trtllm/gdp3_block.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace {

constexpr unsigned kFullWarp = 0xffffffffu;
// The value rows of the state a warp owns. A lane owns kDk / 32 of their key
// columns, so a block of kDv / kRows warps holds a head's whole state in
// registers: over every update of a token and over every token of a launch.
constexpr int kRows = 8;

// One launch's shapes and pointers.
struct Launch {
  int32_t tokens;
  int32_t heads;
  int32_t householder;
  float l2_eps;
  float rms_eps;
  float decay_min;
  const void* conv_out;
  const void* alpha;
  const void* beta;
  const void* z_gate;
  const float* a_neg_exp;
  const float* dt_bias;
  const float* o_norm;
  const float* state;
  const int32_t* valid_len;
  void* out;
  float* new_state;
};

__device__ __forceinline__ float WarpSum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    value += __shfl_xor_sync(kFullWarp, value, offset);
  }
  return value;
}

__device__ __forceinline__ float Softplus(float x) {
  return x > 20.0f ? x : log1pf(expf(x));
}

__device__ __forceinline__ float Sigmoid(float x) {
  const float clamped = fminf(fmaxf(x, -80.0f), 80.0f);
  return 1.0f / (1.0f + expf(-clamped));
}

// The value of the 16 bits of a float16 or a bfloat16.
template <int kAct>
__device__ __forceinline__ float Widen(uint32_t bits) {
  if constexpr (kAct == kLiteRtNvidiaGdp3Float16) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
  } else {
    return __uint_as_float(bits << 16);
  }
}

template <int kAct>
__device__ __forceinline__ float LoadOne(const void* base, size_t index) {
  if constexpr (kAct == kLiteRtNvidiaGdp3Float32) {
    return __ldg(static_cast<const float*>(base) + index);
  } else {
    return Widen<kAct>(__ldg(static_cast<const uint16_t*>(base) + index));
  }
}

// kN (2, 4 or 8) values of an activation from `index`, a multiple of kN, in
// loads of up to 16 bytes.
template <int kAct, int kN>
__device__ __forceinline__ void LoadValues(const void* base, size_t index,
                                           float (&out)[kN]) {
  if constexpr (kAct == kLiteRtNvidiaGdp3Float32) {
    const float* at = static_cast<const float*>(base) + index;
    if constexpr (kN == 2) {
      const float2 raw = __ldg(reinterpret_cast<const float2*>(at));
      out[0] = raw.x;
      out[1] = raw.y;
    } else {
#pragma unroll
      for (int i = 0; i < kN / 4; ++i) {
        const float4 raw = __ldg(reinterpret_cast<const float4*>(at) + i);
        out[4 * i] = raw.x;
        out[4 * i + 1] = raw.y;
        out[4 * i + 2] = raw.z;
        out[4 * i + 3] = raw.w;
      }
    }
  } else {
    const uint16_t* at = static_cast<const uint16_t*>(base) + index;
    uint32_t words[kN / 2];
    if constexpr (kN == 2) {
      words[0] = __ldg(reinterpret_cast<const uint32_t*>(at));
    } else if constexpr (kN == 4) {
      const uint2 raw = __ldg(reinterpret_cast<const uint2*>(at));
      words[0] = raw.x;
      words[1] = raw.y;
    } else {
      const uint4 raw = __ldg(reinterpret_cast<const uint4*>(at));
      words[0] = raw.x;
      words[1] = raw.y;
      words[2] = raw.z;
      words[3] = raw.w;
    }
#pragma unroll
    for (int i = 0; i < kN / 2; ++i) {
      out[2 * i] = Widen<kAct>(words[i] & 0xffffu);
      out[2 * i + 1] = Widen<kAct>(words[i] >> 16);
    }
  }
}

// kN (2, 4 or 8) floats of the state, which the launch may update in place:
// plain loads.
template <int kN>
__device__ __forceinline__ void LoadState(const float* at, float (&out)[kN]) {
  if constexpr (kN == 2) {
    const float2 raw = *reinterpret_cast<const float2*>(at);
    out[0] = raw.x;
    out[1] = raw.y;
  } else {
#pragma unroll
    for (int i = 0; i < kN / 4; ++i) {
      const float4 raw = reinterpret_cast<const float4*>(at)[i];
      out[4 * i] = raw.x;
      out[4 * i + 1] = raw.y;
      out[4 * i + 2] = raw.z;
      out[4 * i + 3] = raw.w;
    }
  }
}

template <int kN>
__device__ __forceinline__ void StoreState(float* at, const float (&in)[kN]) {
  if constexpr (kN == 2) {
    *reinterpret_cast<float2*>(at) = make_float2(in[0], in[1]);
  } else {
#pragma unroll
    for (int i = 0; i < kN / 4; ++i) {
      reinterpret_cast<float4*>(at)[i] = make_float4(
          in[4 * i], in[4 * i + 1], in[4 * i + 2], in[4 * i + 3]);
    }
  }
}

// Rounds to nearest even; float16 saturates at +-65500 first.
template <int kAct>
__device__ __forceinline__ void StoreOne(void* base, size_t index,
                                         float value) {
  if constexpr (kAct == kLiteRtNvidiaGdp3Float32) {
    static_cast<float*>(base)[index] = value;
  } else if constexpr (kAct == kLiteRtNvidiaGdp3Float16) {
    const float clamped =
        value > 65500.0f ? 65500.0f : (value < -65500.0f ? -65500.0f : value);
    static_cast<uint16_t*>(base)[index] =
        __half_as_ushort(__float2half_rn(clamped));
  } else {
    static_cast<uint16_t*>(base)[index] =
        __bfloat16_as_ushort(__float2bfloat16_rn(value));
  }
}

template <int kAct>
__device__ __forceinline__ void StoreZero(void* base, size_t index) {
  if constexpr (kAct == kLiteRtNvidiaGdp3Float32) {
    static_cast<float*>(base)[index] = 0.0f;
  } else {
    static_cast<uint16_t*>(base)[index] = 0;
  }
}

// 1 / sqrt(kDk).
template <int kDk>
__host__ __device__ constexpr float QueryScale() {
  return kDk == 64 ? 0.125f : (kDk == 128 ? 0.08838834764831845f : 0.0625f);
}

// A block per (head, batch row): warp w owns the value rows 8 w .. 8 w + 7 of
// the head's state, lane l their key columns l * kDk / 32 .. A token's
// updates stay inside a warp (shuffles only); its output meets the other
// warps' at one barrier, through two shared buffers that alternate by token:
// the rows a token reads after its barrier are next written two tokens
// later, after the barrier in between.
template <int kDk, int kDv, int kAct>
__global__ void __launch_bounds__((kDv / kRows) * 32) Gdp3Kernel(Launch a) {
  constexpr int kCols = kDk / 32;
  constexpr int kWarps = kDv / kRows;
  const int h = blockIdx.x;
  const int b = blockIdx.y;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int value = threadIdx.x;  // the value this thread stores, below kDv
  const size_t heads = a.heads;
  const size_t updates = a.householder;
  const size_t width = heads * (kDk + updates * (kDk + kDv));
  const size_t first_key = heads * kDk + h * static_cast<size_t>(kDk) +
                           static_cast<size_t>(lane) * kCols;
  const size_t first_value = heads * (1 + updates) * kDk +
                             h * static_cast<size_t>(kDv) + kRows * warp;

  __shared__ float sh_y[2][kDv];
  __shared__ float sh_squares[2][kWarps];

  const size_t state_at =
      ((static_cast<size_t>(b) * heads + h) * kDv + kRows * warp) * kDk +
      static_cast<size_t>(lane) * kCols;
  float s[kRows][kCols];
#pragma unroll
  for (int j = 0; j < kRows; ++j) {
    LoadState<kCols>(a.state + state_at + static_cast<size_t>(j) * kDk, s[j]);
  }

  int active = a.tokens;
  if (a.valid_len != nullptr) {
    active = min(max(__ldg(a.valid_len), 0), a.tokens);
  }
  const float a_neg_exp = __ldg(a.a_neg_exp + h);
  const float dt_bias = __ldg(a.dt_bias + h);
  const float norm_weight =
      value < kDv ? __ldg(a.o_norm + h * static_cast<size_t>(kDv) + value)
                  : 0.0f;

  for (int t = 0; t < active; ++t) {
    const size_t row = static_cast<size_t>(b) * a.tokens + t;
    const size_t conv = row * width;

    // The decay, of a token's first update only.
    float g = a_neg_exp *
              Softplus(LoadOne<kAct>(a.alpha, row * heads + h) + dt_bias);
    if (a.decay_min < 0.0f) g = fminf(fmaxf(g, a.decay_min), 0.0f);
    float decay = expf(fminf(fmaxf(g, -80.0f), 0.0f));
    if (a.decay_min > 0.0f) decay = fmaxf(decay, a.decay_min);

    for (int r = 0; r < a.householder; ++r) {
      float k[kCols];
      LoadValues<kAct, kCols>(a.conv_out,
                              conv + first_key + r * heads * kDk, k);
      float squares = 0.0f;
#pragma unroll
      for (int c = 0; c < kCols; ++c) squares = fmaf(k[c], k[c], squares);
      const float k_factor = rsqrtf(WarpSum(squares) + a.l2_eps);
#pragma unroll
      for (int c = 0; c < kCols; ++c) k[c] *= k_factor;

      const float write =
          Sigmoid(LoadOne<kAct>(a.beta, (row * updates + r) * heads + h));
      const float d = r == 0 ? decay : 1.0f;
      float v[kRows];
      LoadValues<kAct, kRows>(a.conv_out,
                              conv + first_value + r * heads * kDv, v);
#pragma unroll
      for (int j = 0; j < kRows; ++j) {
        float dot = 0.0f;
#pragma unroll
        for (int c = 0; c < kCols; ++c) dot = fmaf(s[j][c], k[c], dot);
        const float delta = fmaf(-WarpSum(dot), d, v[j]) * write;
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
          s[j][c] = fmaf(s[j][c], d, k[c] * delta);
        }
      }
    }

    // The output, read once after the last update.
    float q[kCols];
    LoadValues<kAct, kCols>(
        a.conv_out,
        conv + h * static_cast<size_t>(kDk) + static_cast<size_t>(lane) * kCols,
        q);
    float squares = 0.0f;
#pragma unroll
    for (int c = 0; c < kCols; ++c) squares = fmaf(q[c], q[c], squares);
    const float q_factor =
        rsqrtf(WarpSum(squares) + a.l2_eps) * QueryScale<kDk>();
#pragma unroll
    for (int c = 0; c < kCols; ++c) q[c] *= q_factor;

    const int parity = t & 1;
    float z[kRows];
    if (lane == 0) {
      LoadValues<kAct, kRows>(a.z_gate,
                              (row * heads + h) * kDv + kRows * warp, z);
    }
    float gated_squares = 0.0f;
#pragma unroll
    for (int j = 0; j < kRows; ++j) {
      float dot = 0.0f;
#pragma unroll
      for (int c = 0; c < kCols; ++c) dot = fmaf(s[j][c], q[c], dot);
      const float y = WarpSum(dot);
      if (lane == 0) {
        const float gated = y * (z[j] * Sigmoid(z[j]));
        sh_y[parity][kRows * warp + j] = gated;
        gated_squares += gated * gated;
      }
    }
    if (lane == 0) sh_squares[parity][warp] = gated_squares;
    __syncthreads();

    if (value < kDv) {
      // The warps' squares in one order, whatever the device.
      float parts[kWarps];
#pragma unroll
      for (int w = 0; w < kWarps; ++w) parts[w] = sh_squares[parity][w];
#pragma unroll
      for (int count = kWarps; count > 1; count /= 2) {
#pragma unroll
        for (int w = 0; w < count / 2; ++w) {
          parts[w] = parts[2 * w] + parts[2 * w + 1];
        }
      }
      const float factor =
          rsqrtf(parts[0] / static_cast<float>(kDv) + a.rms_eps);
      StoreOne<kAct>(a.out, (row * heads + h) * kDv + value,
                     sh_y[parity][value] * factor * norm_weight);
    }
  }

  // The rows past the valid length: zeros.
  if (value < kDv) {
    for (int t = active; t < a.tokens; ++t) {
      const size_t row = static_cast<size_t>(b) * a.tokens + t;
      StoreZero<kAct>(a.out, (row * heads + h) * kDv + value);
    }
  }

#pragma unroll
  for (int j = 0; j < kRows; ++j) {
    StoreState<kCols>(a.new_state + state_at + static_cast<size_t>(j) * kDk,
                      s[j]);
  }
}

template <int kDk, int kDv>
cudaError_t LaunchShape(const Launch& a, int32_t act_type, dim3 grid,
                        cudaStream_t stream) {
  constexpr int kThreads = (kDv / kRows) * 32;
  switch (act_type) {
    case kLiteRtNvidiaGdp3Float32:
      Gdp3Kernel<kDk, kDv, kLiteRtNvidiaGdp3Float32>
          <<<grid, kThreads, 0, stream>>>(a);
      break;
    case kLiteRtNvidiaGdp3Float16:
      Gdp3Kernel<kDk, kDv, kLiteRtNvidiaGdp3Float16>
          <<<grid, kThreads, 0, stream>>>(a);
      break;
    case kLiteRtNvidiaGdp3BFloat16:
      Gdp3Kernel<kDk, kDv, kLiteRtNvidiaGdp3BFloat16>
          <<<grid, kThreads, 0, stream>>>(a);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  return cudaPeekAtLastError();
}

template <int kDk>
cudaError_t LaunchKeyDim(const Launch& a, const LiteRtNvidiaGdp3Params& p,
                         dim3 grid, cudaStream_t stream) {
  switch (p.value_dim) {
    case 32:
      return LaunchShape<kDk, 32>(a, p.act_type, grid, stream);
    case 64:
      return LaunchShape<kDk, 64>(a, p.act_type, grid, stream);
    case 128:
      return LaunchShape<kDk, 128>(a, p.act_type, grid, stream);
    default:
      return cudaErrorInvalidValue;
  }
}

}  // namespace

extern "C" cudaError_t LiteRtNvidiaLaunchGdp3Block(
    const LiteRtNvidiaGdp3Params* p, const void* conv_out, const void* alpha,
    const void* beta, const void* z_gate, const float* a_neg_exp,
    const float* dt_bias, const float* o_norm, const float* state,
    const int32_t* valid_len, void* out, float* new_state,
    cudaStream_t stream) {
  if (!LiteRtNvidiaGdp3Supports(p) || conv_out == nullptr ||
      alpha == nullptr || beta == nullptr || z_gate == nullptr ||
      a_neg_exp == nullptr || dt_bias == nullptr || o_norm == nullptr ||
      state == nullptr || out == nullptr || new_state == nullptr) {
    return cudaErrorInvalidValue;
  }
  Launch a{};
  a.tokens = p->tokens;
  a.heads = p->heads;
  a.householder = p->householder;
  a.l2_eps = p->l2_eps;
  a.rms_eps = p->rms_eps;
  a.decay_min = p->decay_min;
  a.conv_out = conv_out;
  a.alpha = alpha;
  a.beta = beta;
  a.z_gate = z_gate;
  a.a_neg_exp = a_neg_exp;
  a.dt_bias = dt_bias;
  a.o_norm = o_norm;
  a.state = state;
  a.valid_len = valid_len;
  a.out = out;
  a.new_state = new_state;
  const dim3 grid(p->heads, p->batch);
  switch (p->key_dim) {
    case 64:
      return LaunchKeyDim<64>(a, *p, grid, stream);
    case 128:
      return LaunchKeyDim<128>(a, *p, grid, stream);
    case 256:
      return LaunchKeyDim<256>(a, *p, grid, stream);
    default:
      return cudaErrorInvalidValue;
  }
}
