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

#include "litert/vendors/nvidia/trtllm/wide_residual.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace {

constexpr unsigned kFullWarp = 0xffffffffu;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kChunk = 4;  // values a load: 8 or 16 bytes
// The read keeps a row's weighted sums in registers between their square sum
// and their store when a thread has at most this many chunks of them: rows
// of up to kThreads * kHeldChunks * kChunk values.
constexpr int kHeldChunks = 8;
constexpr int kMaxHeldDim = kThreads * kHeldChunks * kChunk;
constexpr int kMaxStreams = 8;

struct ReadLaunch {
  int32_t streams;
  int32_t dim;
  float eps;
  float read_w[kMaxStreams];
  const void* x;
  const float* norm_w;
  void* out;
};

struct WriteLaunch {
  int32_t streams;
  int32_t dim;
  float ret_w[kMaxStreams];
  float write_w[kMaxStreams];
  uint64_t chunks;  // of the launch: rows * dim / kChunk
  const void* x;
  const void* update;
  void* out;
};

__device__ __forceinline__ float WarpSum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    value += __shfl_xor_sync(kFullWarp, value, offset);
  }
  return value;
}

// The value of the 16 bits of a float16 or a bfloat16.
template <int kAct>
__device__ __forceinline__ float Widen(uint32_t bits) {
  if constexpr (kAct == kLiteRtNvidiaWideResidualFloat16) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
  } else {
    return __uint_as_float(bits << 16);
  }
}

// The 16 bits of `value` rounded to nearest even; float16 saturates at
// +-65500 first.
template <int kAct>
__device__ __forceinline__ uint32_t Narrow(float value) {
  if constexpr (kAct == kLiteRtNvidiaWideResidualFloat16) {
    const float clamped =
        value > 65500.0f ? 65500.0f : (value < -65500.0f ? -65500.0f : value);
    return __half_as_ushort(__float2half_rn(clamped));
  } else {
    return __bfloat16_as_ushort(__float2bfloat16_rn(value));
  }
}

// A chunk of an activation from `index`, a multiple of kChunk, in one load.
// kCached: the launch does not write what it reads here.
template <int kAct, bool kCached>
__device__ __forceinline__ void LoadChunk(const void* base, size_t index,
                                          float (&out)[kChunk]) {
  if constexpr (kAct == kLiteRtNvidiaWideResidualFloat32) {
    const float4* at =
        reinterpret_cast<const float4*>(static_cast<const float*>(base) + index);
    const float4 raw = kCached ? __ldg(at) : *at;
    out[0] = raw.x;
    out[1] = raw.y;
    out[2] = raw.z;
    out[3] = raw.w;
  } else {
    const uint2* at = reinterpret_cast<const uint2*>(
        static_cast<const uint16_t*>(base) + index);
    const uint2 raw = kCached ? __ldg(at) : *at;
    out[0] = Widen<kAct>(raw.x & 0xffffu);
    out[1] = Widen<kAct>(raw.x >> 16);
    out[2] = Widen<kAct>(raw.y & 0xffffu);
    out[3] = Widen<kAct>(raw.y >> 16);
  }
}

template <int kAct>
__device__ __forceinline__ void StoreChunk(void* base, size_t index,
                                           const float (&in)[kChunk]) {
  if constexpr (kAct == kLiteRtNvidiaWideResidualFloat32) {
    *reinterpret_cast<float4*>(static_cast<float*>(base) + index) =
        make_float4(in[0], in[1], in[2], in[3]);
  } else {
    *reinterpret_cast<uint2*>(static_cast<uint16_t*>(base) + index) =
        make_uint2(Narrow<kAct>(in[0]) | (Narrow<kAct>(in[1]) << 16),
                   Narrow<kAct>(in[2]) | (Narrow<kAct>(in[3]) << 16));
  }
}

// A chunk of a row's weighted sum: the streams in order, from zero.
template <int kAct>
__device__ __forceinline__ void WeightedChunk(const ReadLaunch& a,
                                              size_t row_at, int chunk,
                                              float (&acc)[kChunk]) {
#pragma unroll
  for (int c = 0; c < kChunk; ++c) acc[c] = 0.0f;
  for (int s = 0; s < a.streams; ++s) {
    float x[kChunk];
    LoadChunk<kAct, true>(
        a.x,
        row_at + static_cast<size_t>(s) * a.dim +
            static_cast<size_t>(chunk) * kChunk,
        x);
#pragma unroll
    for (int c = 0; c < kChunk; ++c) acc[c] = fmaf(x[c], a.read_w[s], acc[c]);
  }
}

template <int kAct>
__device__ __forceinline__ void StoreNormed(const ReadLaunch& a, size_t row,
                                            int chunk, float factor,
                                            const float (&acc)[kChunk]) {
  const float4 weight = __ldg(reinterpret_cast<const float4*>(a.norm_w) + chunk);
  const float normed[kChunk] = {
      acc[0] * factor * weight.x, acc[1] * factor * weight.y,
      acc[2] * factor * weight.z, acc[3] * factor * weight.w};
  StoreChunk<kAct>(a.out,
                   row * a.dim + static_cast<size_t>(chunk) * kChunk, normed);
}

// A block a row; chunk i of the row belongs to thread i mod kThreads. The
// squares: a thread's chunks in order, its warp by shuffles, the warps
// through shared memory in one order. kHold: the weighted sums wait in
// registers for the norm's factor, so every stream value is read once;
// longer rows compute them again.
template <int kAct, bool kHold>
__global__ void __launch_bounds__(kThreads) ReadKernel(ReadLaunch a) {
  const int chunks = a.dim / kChunk;
  const size_t row = blockIdx.x;
  const size_t row_at = row * a.streams * a.dim;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  __shared__ float sh_squares[kWarps];

  float held[kHold ? kHeldChunks : 1][kChunk];
  float squares = 0.0f;
  if constexpr (kHold) {
#pragma unroll
    for (int n = 0; n < kHeldChunks; ++n) {
      const int chunk = threadIdx.x + n * kThreads;
      if (chunk < chunks) {
        WeightedChunk<kAct>(a, row_at, chunk, held[n]);
#pragma unroll
        for (int c = 0; c < kChunk; ++c) {
          squares = fmaf(held[n][c], held[n][c], squares);
        }
      }
    }
  } else {
    for (int chunk = threadIdx.x; chunk < chunks; chunk += kThreads) {
      float acc[kChunk];
      WeightedChunk<kAct>(a, row_at, chunk, acc);
#pragma unroll
      for (int c = 0; c < kChunk; ++c) squares = fmaf(acc[c], acc[c], squares);
    }
  }

  const float warp_squares = WarpSum(squares);
  if (lane == 0) sh_squares[warp] = warp_squares;
  __syncthreads();
  const float total = ((sh_squares[0] + sh_squares[1]) +
                       (sh_squares[2] + sh_squares[3])) +
                      ((sh_squares[4] + sh_squares[5]) +
                       (sh_squares[6] + sh_squares[7]));
  const float factor = rsqrtf(total / static_cast<float>(a.dim) + a.eps);

  if constexpr (kHold) {
#pragma unroll
    for (int n = 0; n < kHeldChunks; ++n) {
      const int chunk = threadIdx.x + n * kThreads;
      if (chunk < chunks) StoreNormed<kAct>(a, row, chunk, factor, held[n]);
    }
  } else {
    for (int chunk = threadIdx.x; chunk < chunks; chunk += kThreads) {
      float acc[kChunk];
      WeightedChunk<kAct>(a, row_at, chunk, acc);
      StoreNormed<kAct>(a, row, chunk, factor, acc);
    }
  }
}

// A thread a chunk of a row: it reads the chunk of the update once and each
// stream's chunk before it writes it, so the streams may update in place.
template <int kAct>
__global__ void __launch_bounds__(kThreads) WriteKernel(WriteLaunch a) {
  const uint64_t index =
      static_cast<uint64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (index >= a.chunks) return;
  const uint64_t row_chunks = a.dim / kChunk;
  const size_t row = index / row_chunks;
  const size_t column = (index % row_chunks) * kChunk;
  float update[kChunk];
  LoadChunk<kAct, true>(a.update, row * a.dim + column, update);
  for (int s = 0; s < a.streams; ++s) {
    const size_t at = (row * a.streams + s) * a.dim + column;
    float x[kChunk];
    LoadChunk<kAct, false>(a.x, at, x);
    float y[kChunk];
#pragma unroll
    for (int c = 0; c < kChunk; ++c) {
      y[c] = fmaf(x[c], a.ret_w[s], update[c] * a.write_w[s]);
    }
    StoreChunk<kAct>(a.out, at, y);
  }
}

template <int kAct>
cudaError_t LaunchRead(const ReadLaunch& a, int32_t rows,
                       cudaStream_t stream) {
  if (a.dim <= kMaxHeldDim) {
    ReadKernel<kAct, true><<<rows, kThreads, 0, stream>>>(a);
  } else {
    ReadKernel<kAct, false><<<rows, kThreads, 0, stream>>>(a);
  }
  return cudaPeekAtLastError();
}

}  // namespace

extern "C" cudaError_t LiteRtNvidiaLaunchWideResidualRead(
    const LiteRtNvidiaWideResidualParams* p, const void* streams,
    const float* norm_w, void* out, cudaStream_t stream) {
  if (!LiteRtNvidiaWideResidualSupports(p) || streams == nullptr ||
      norm_w == nullptr || out == nullptr) {
    return cudaErrorInvalidValue;
  }
  ReadLaunch a{};
  a.streams = p->streams;
  a.dim = p->dim;
  a.eps = p->eps;
  for (int s = 0; s < kMaxStreams; ++s) a.read_w[s] = p->w0[s];
  a.x = streams;
  a.norm_w = norm_w;
  a.out = out;
  switch (p->act_type) {
    case kLiteRtNvidiaWideResidualFloat32:
      return LaunchRead<kLiteRtNvidiaWideResidualFloat32>(a, p->rows, stream);
    case kLiteRtNvidiaWideResidualFloat16:
      return LaunchRead<kLiteRtNvidiaWideResidualFloat16>(a, p->rows, stream);
    case kLiteRtNvidiaWideResidualBFloat16:
      return LaunchRead<kLiteRtNvidiaWideResidualBFloat16>(a, p->rows, stream);
    default:
      return cudaErrorInvalidValue;
  }
}

extern "C" cudaError_t LiteRtNvidiaLaunchWideResidualWrite(
    const LiteRtNvidiaWideResidualParams* p, const void* streams,
    const void* update, void* streams_out, cudaStream_t stream) {
  if (!LiteRtNvidiaWideResidualSupports(p) || streams == nullptr ||
      update == nullptr || streams_out == nullptr) {
    return cudaErrorInvalidValue;
  }
  WriteLaunch a{};
  a.streams = p->streams;
  a.dim = p->dim;
  for (int s = 0; s < kMaxStreams; ++s) {
    a.ret_w[s] = p->w0[s];
    a.write_w[s] = p->w1[s];
  }
  a.chunks = static_cast<uint64_t>(p->rows) * (p->dim / kChunk);
  a.x = streams;
  a.update = update;
  a.out = streams_out;
  const unsigned blocks =
      static_cast<unsigned>((a.chunks + kThreads - 1) / kThreads);
  switch (p->act_type) {
    case kLiteRtNvidiaWideResidualFloat32:
      WriteKernel<kLiteRtNvidiaWideResidualFloat32>
          <<<blocks, kThreads, 0, stream>>>(a);
      break;
    case kLiteRtNvidiaWideResidualFloat16:
      WriteKernel<kLiteRtNvidiaWideResidualFloat16>
          <<<blocks, kThreads, 0, stream>>>(a);
      break;
    case kLiteRtNvidiaWideResidualBFloat16:
      WriteKernel<kLiteRtNvidiaWideResidualBFloat16>
          <<<blocks, kThreads, 0, stream>>>(a);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  return cudaPeekAtLastError();
}
