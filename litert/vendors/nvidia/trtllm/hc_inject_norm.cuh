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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_HC_INJECT_NORM_CUH_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_HC_INJECT_NORM_CUH_

// The arithmetic of hc_inject_norm.h, a value at a time, for the kernels that
// compute it: LiteRtNvidiaLaunchHcInjectNorm's, and any that folds the same
// steps into a launch of its own and is to give the same bits. Every
// operation is spelled out (a product and a sum are never fused, a rounding
// is where the model's graph holds a FLOAT16 tensor), and the order of a
// stream's sum of squares depends on its width alone (HcSumLanes).

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace litert::nvidia::hc_inject_norm {

constexpr int kHcWarp = 32;
// The virtual lanes a stream's squares are summed in: 4-element group q
// (elements 4*q .. 4*q + 3) belongs to lane q mod 256.
constexpr int kHcLanes = 256;
constexpr int kHcLaneVec = 4;
// Their groups of a warp's width, which add as a warp's shuffle tree does.
constexpr int kHcGroups = kHcLanes / kHcWarp;

// The FP32 value of BF16 bits: they are its high half.
__device__ __forceinline__ float HcBf16ToFloat(uint16_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

// Four packed BF16 values (`uint2`) unpacked to FP32.
__device__ __forceinline__ float4 HcUnpackBf16x4(uint2 packed) {
  return make_float4(__uint_as_float(packed.x << 16),
                     __uint_as_float(packed.x & 0xffff0000u),
                     __uint_as_float(packed.y << 16),
                     __uint_as_float(packed.y & 0xffff0000u));
}

// The bits of fl16(value), rounded to nearest even.
__device__ __forceinline__ uint16_t HcFloatToBf16(float value) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(value));
}

// Packs four already-rounded BF16 values (as FP32) into a `uint2`.
__device__ __forceinline__ uint2 HcPackRoundedBf16x4(float a, float b, float c,
                                                     float d) {
  const uint32_t ax = __float_as_uint(a) >> 16;
  const uint32_t bx = __float_as_uint(b) & 0xffff0000u;
  const uint32_t cx = __float_as_uint(c) >> 16;
  const uint32_t dx = __float_as_uint(d) & 0xffff0000u;
  return make_uint2(ax | bx, cx | dx);
}

// Packs four BF16 bit patterns into a `uint2`.
__device__ __forceinline__ uint2 HcPackBits4(uint16_t a, uint16_t b, uint16_t c,
                                             uint16_t d) {
  return make_uint2(
      static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16),
      static_cast<uint32_t>(c) | (static_cast<uint32_t>(d) << 16));
}

// fl16(value) as FP32.
__device__ __forceinline__ float HcRound(float value) {
  return HcBf16ToFloat(HcFloatToBf16(value));
}

// How far an FP32 sigmoid is to be from the middle of two BF16 values, in FP32
// units in the last place, for HcSigmoid to round it: many times the few
// units its error is (the exponential's, the sum's, the quotient's, and the
// rounding of the double precision one to FP32).
constexpr uint32_t kHcSigmoidGuard = 64;

// fl16(sigmoid(value)): the sigmoid in double precision, rounded once. Few
// values a launch take it (a stream's inject logit, a row's gate logit), and
// most of those need no double precision: the FP32 sigmoid of a value within
// [-64, 64] (where neither it nor its exponential is subnormal) that is
// farther than kHcSigmoidGuard from the middle of two BF16 values rounds to
// the BF16 value the double precision one does, since the two are much closer
// to each other than that. The others (and a NaN) take double precision.
__device__ __forceinline__ float HcSigmoid(float value) {
  if (value >= -64.0f && value <= 64.0f) {
    const float single = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-value)));
    // The bits a BF16 drops: 0x8000 is the middle of two BF16 values.
    const uint32_t low = __float_as_uint(single) & 0xffffu;
    if (low - (0x8000u - kHcSigmoidGuard) > 2u * kHcSigmoidGuard) {
      return HcRound(single);
    }
  }
  const double sigmoid = 1.0 / (1.0 + exp(-static_cast<double>(value)));
  return HcRound(static_cast<float>(sigmoid));
}

// The weight of a stream's injection, 2 * fl16(sigmoid(inject_logit)): the
// doubling is exact.
__device__ __forceinline__ float HcInjectGate(float inject_logit) {
  return 2.0f * HcSigmoid(inject_logit);
}

// A mixture-of-experts sublayer's value, fl16(experts + fl16(gate * shared)),
// with gate = fl16(sigmoid(fl16(gate_logit))).
__device__ __forceinline__ float HcMoeSub(float experts, float shared,
                                          float gate) {
  return HcRound(__fadd_rn(experts, HcRound(__fmul_rn(gate, shared))));
}

// A stream's new value, fl16(stream + fl16(sub * gate)), with gate =
// HcInjectGate of the stream.
__device__ __forceinline__ float HcInject(float stream, float sub,
                                          float gate) {
  return HcRound(__fadd_rn(stream, HcRound(__fmul_rn(sub, gate))));
}

// sum + value^2 as a product and a sum.
__device__ __forceinline__ float HcAddSquare(float sum, float value) {
  return __fadd_rn(sum, __fmul_rn(value, value));
}

// Adds the squares of four consecutive elements in ascending order.
__device__ __forceinline__ float HcAddSquares4(float sum, float4 v) {
  sum = HcAddSquare(sum, v.x);
  sum = HcAddSquare(sum, v.y);
  sum = HcAddSquare(sum, v.z);
  return HcAddSquare(sum, v.w);
}

// 1 / sqrt(sum_squares / width + eps).
__device__ __forceinline__ float HcNormFactor(float sum_squares, int width,
                                              float eps) {
  const float mean = __fdiv_rn(sum_squares, static_cast<float>(width));
  return __fdiv_rn(1.0f, sqrtf(__fadd_rn(mean, eps)));
}

// The bits of fl16(fl16(value * factor) * scale).
__device__ __forceinline__ uint16_t HcNormed(float value, float factor,
                                             float scale) {
  return HcFloatToBf16(__fmul_rn(HcRound(__fmul_rn(value, factor)), scale));
}

// The sum of a stream's 256 lane sums in the order of hc_inject_norm.h, in
// every thread of a block of kThreads threads (128 or 256, all of them
// calling): lane_sums[i] is the sum of lane threadIdx.x + i * kThreads, which
// the thread added in ascending element order from 0. `group_sums` is
// kHcGroups floats of shared memory, which the block must not write again
// before a barrier of its own.
template <int kThreads>
__device__ __forceinline__ float HcSumLanes(
    const float (&lane_sums)[kHcLanes / kThreads], float* group_sums) {
  static_assert(kThreads == 128 || kThreads == 256,
                "a thread holds one lane or two");
  constexpr int kPerThread = kHcLanes / kThreads;
  const int lane = static_cast<int>(threadIdx.x) % kHcWarp;
  const int warp = static_cast<int>(threadIdx.x) / kHcWarp;
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    float sum = lane_sums[i];
#pragma unroll
    for (int offset = kHcWarp / 2; offset > 0; offset >>= 1) {
      sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, offset));
    }
    if (lane == 0) group_sums[warp + i * (kThreads / kHcWarp)] = sum;
  }
  __syncthreads();
  float total = 0.0f;
#pragma unroll
  for (int group = 0; group < kHcGroups; ++group) {
    total = __fadd_rn(total, group_sums[group]);
  }
  return total;
}

// HcSumLanes of kStreams streams at once, in every thread of a block of
// kHcLanes threads (all of them calling), each a lane of every stream:
// totals[c] is the sum of the lane sums of stream c, lane_sums[c] in the
// thread of that lane, in the order of HcSumLanes, and the streams share one
// barrier. `group_sums` is kStreams * kHcGroups floats of shared memory, which
// the block must not write again before a barrier of its own.
template <int kStreams>
__device__ __forceinline__ void HcSumLanesMulti(
    const float (&lane_sums)[kStreams], float* group_sums,
    float (&totals)[kStreams]) {
  const int lane = static_cast<int>(threadIdx.x) % kHcWarp;
  const int warp = static_cast<int>(threadIdx.x) / kHcWarp;
#pragma unroll
  for (int c = 0; c < kStreams; ++c) {
    float sum = lane_sums[c];
#pragma unroll
    for (int offset = kHcWarp / 2; offset > 0; offset >>= 1) {
      sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, offset));
    }
    if (lane == 0) group_sums[c * kHcGroups + warp] = sum;
  }
  __syncthreads();
#pragma unroll
  for (int c = 0; c < kStreams; ++c) {
    float total = 0.0f;
#pragma unroll
    for (int group = 0; group < kHcGroups; ++group) {
      total = __fadd_rn(total, group_sums[c * kHcGroups + group]);
    }
    totals[c] = total;
  }
}

}  // namespace litert::nvidia::hc_inject_norm

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_HC_INJECT_NORM_CUH_
