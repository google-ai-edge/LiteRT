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

#include "litert/vendors/nvidia/trtllm/hc_inject_norm.h"

#include <atomic>
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>
#include "litert/vendors/nvidia/trtllm/hc_inject_norm.cuh"

namespace litert::nvidia::hc_inject_norm {
namespace {

// Loads a row's injection gate (warp 0) and, for MoE, its shared-expert gate
// (warp 1) into `gates[2]`. Called before a block barrier so the two double
// precision sigmoids run concurrently with each other and with the block's
// global loads.
template <int kInject>
__device__ __forceinline__ void ComputeGates(
    const LiteRtNvidiaHcInjectNormParams& p, int tid, size_t row, int stream,
    const uint16_t* __restrict__ inject_logits,
    const void* __restrict__ gate_logit, float* gates) {
  if constexpr (kInject != kLiteRtNvidiaHcInjectNone) {
    if (tid == 0) {
      gates[0] = HcInjectGate(HcBf16ToFloat(__ldg(
          inject_logits + row * static_cast<size_t>(p.logits_stride) +
          p.logits_offset + stream)));
    }
    if constexpr (kInject == kLiteRtNvidiaHcInjectMoe) {
      if (tid == kHcWarp) {
        const float logit =
            p.gate_logit_fp32 != 0
                ? HcRound(__ldg(static_cast<const float*>(gate_logit) + row))
                : HcBf16ToFloat(
                      __ldg(static_cast<const uint16_t*>(gate_logit) + row));
        gates[1] = HcSigmoid(logit);
      }
    }
  }
}

// Vectorized zero-dynamic-SMEM kernel for aligned buffers with width % 4 == 0
// and width <= kSteps * kHcLanes * 4. One block per (row, stream); each thread
// owns kPerThread virtual lanes (1 for 256 threads, 2 for 128 threads) and
// stages its stream chunks in registers across the norm reduction. All stream
// loads issue before the gate barrier so in-place writes to `streams_out`
// never stall or race with reads of `streams`. The norm's scale is loaded
// with them where a thread's registers hold it (as the sublayer's values are),
// so its values are there when the sum of squares is and no load waits behind
// the sum's barrier.
template <int kThreads, int kInject, bool kNorm, int kSteps>
__global__ void __launch_bounds__(kThreads)
    HcInjectNormVecKernel(LiteRtNvidiaHcInjectNormParams p,
                          const uint2* streams, const uint2* __restrict__ sub,
                          const uint2* __restrict__ shared,
                          const void* __restrict__ gate_logit,
                          const uint16_t* __restrict__ inject_logits,
                          const uint2* __restrict__ scale, uint2* streams_out,
                          uint2* __restrict__ normed_out) {
  static_assert(kThreads == 128 || kThreads == 256,
                "a thread holds one lane or two");
  constexpr int kPerThread = kHcLanes / kThreads;
  constexpr bool kPrefetchSub =
      kInject != kLiteRtNvidiaHcInjectNone && (kPerThread * kSteps) <= 4;
  constexpr bool kPrefetchShared =
      kInject == kLiteRtNvidiaHcInjectMoe && (kPerThread * kSteps) <= 4;
  constexpr bool kPrefetchScale = kNorm && (kPerThread * kSteps) <= 4;
  __shared__ float group_sums[kNorm ? kHcGroups : 1];
  __shared__ float gates[kInject != kLiteRtNvidiaHcInjectNone ? 2 : 1];

  const int tid = static_cast<int>(threadIdx.x);
  const size_t row = blockIdx.x / static_cast<unsigned>(p.streams);
  const int stream = static_cast<int>(blockIdx.x % p.streams);
  const int total4 = p.width >> 2;
  const size_t row_base4 = row * static_cast<size_t>(total4);
  const size_t stream_base4 =
      (row * static_cast<size_t>(p.streams) + stream) * total4;

  uint2 s_vec[kPerThread][kSteps];
  uint2 sub_vec[kPrefetchSub ? kPerThread : 1][kPrefetchSub ? kSteps : 1];
  uint2 sh_vec[kPrefetchShared ? kPerThread : 1][kPrefetchShared ? kSteps : 1];
  uint2 sc_vec[kPrefetchScale ? kPerThread : 1][kPrefetchScale ? kSteps : 1];
  const size_t scale_base4 = static_cast<size_t>(stream) * total4;

#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    const int lane_id = tid + i * kThreads;
#pragma unroll
    for (int s = 0; s < kSteps; ++s) {
      const int idx4 = lane_id + s * kHcLanes;
      if (idx4 < total4) {
        if constexpr (kInject == kLiteRtNvidiaHcInjectNone) {
          s_vec[i][s] = __ldg(streams + stream_base4 + idx4);
        } else {
          s_vec[i][s] = streams[stream_base4 + idx4];
        }
        if constexpr (kPrefetchSub) {
          sub_vec[i][s] = __ldg(sub + row_base4 + idx4);
        }
        if constexpr (kPrefetchShared) {
          sh_vec[i][s] = __ldg(shared + row_base4 + idx4);
        }
        if constexpr (kPrefetchScale) {
          sc_vec[i][s] = __ldg(scale + scale_base4 + idx4);
        }
      }
    }
  }

  float inject_gate = 0.0f;
  float moe_gate = 0.0f;
  if constexpr (kInject != kLiteRtNvidiaHcInjectNone) {
    ComputeGates<kInject>(p, tid, row, stream, inject_logits, gate_logit,
                          gates);
    __syncthreads();
    inject_gate = gates[0];
    if constexpr (kInject == kLiteRtNvidiaHcInjectMoe) {
      moe_gate = gates[1];
    }
  }

  float lane_sums[kPerThread] = {};
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    const int lane_id = tid + i * kThreads;
#pragma unroll
    for (int s = 0; s < kSteps; ++s) {
      const int idx4 = lane_id + s * kHcLanes;
      if (idx4 < total4) {
        float4 v = HcUnpackBf16x4(s_vec[i][s]);
        if constexpr (kInject != kLiteRtNvidiaHcInjectNone) {
          const uint2 raw_sub = kPrefetchSub
                                    ? sub_vec[i][s]
                                    : __ldg(sub + row_base4 + idx4);
          float4 sv = HcUnpackBf16x4(raw_sub);
          if constexpr (kInject == kLiteRtNvidiaHcInjectMoe) {
            const uint2 raw_sh = kPrefetchShared
                                     ? sh_vec[i][s]
                                     : __ldg(shared + row_base4 + idx4);
            const float4 shv = HcUnpackBf16x4(raw_sh);
            sv.x = HcMoeSub(sv.x, shv.x, moe_gate);
            sv.y = HcMoeSub(sv.y, shv.y, moe_gate);
            sv.z = HcMoeSub(sv.z, shv.z, moe_gate);
            sv.w = HcMoeSub(sv.w, shv.w, moe_gate);
          }
          v.x = HcInject(v.x, sv.x, inject_gate);
          v.y = HcInject(v.y, sv.y, inject_gate);
          v.z = HcInject(v.z, sv.z, inject_gate);
          v.w = HcInject(v.w, sv.w, inject_gate);
          const uint2 out_s = HcPackRoundedBf16x4(v.x, v.y, v.z, v.w);
          s_vec[i][s] = out_s;
          if (streams_out != nullptr) {
            streams_out[stream_base4 + idx4] = out_s;
          }
        }
        if constexpr (kNorm) {
          lane_sums[i] = HcAddSquares4(lane_sums[i], v);
        }
      }
    }
  }

  if constexpr (!kNorm) return;
  const float factor =
      HcNormFactor(HcSumLanes<kThreads>(lane_sums, group_sums), p.width, p.eps);
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    const int lane_id = tid + i * kThreads;
#pragma unroll
    for (int s = 0; s < kSteps; ++s) {
      const int idx4 = lane_id + s * kHcLanes;
      if (idx4 < total4) {
        const float4 v = HcUnpackBf16x4(s_vec[i][s]);
        const uint2 raw_scale = kPrefetchScale
                                    ? sc_vec[i][s]
                                    : __ldg(scale + scale_base4 + idx4);
        const float4 sc = HcUnpackBf16x4(raw_scale);
        normed_out[stream_base4 + idx4] = HcPackBits4(
            HcNormed(v.x, factor, sc.x), HcNormed(v.y, factor, sc.y),
            HcNormed(v.z, factor, sc.z), HcNormed(v.w, factor, sc.w));
      }
    }
  }
}

// The streams of a row that a block of HcInjectNormRowKernel takes: the one
// count it is instantiated for.
constexpr int kHcRowStreams = 4;
// The fewest rows whose launch is of a block for each row. Fewer rows have
// more of the device at work on them with a block for each of their streams.
constexpr int kHcRowMinRows = 64;

// HcInjectNormVecKernel with one block per row, which takes the row's
// kStreams streams: each of its kHcLanes threads is a virtual lane of every
// stream, as in a block of that many threads of one stream, so a stream's sum
// has the same order and the launch the same bits. A row's sublayer values
// are loaded, and a mixture of experts' put together, once for all of its
// streams rather than once in each stream's block, and the block has two
// barriers (the gates' and the sums') whatever its streams. A thread loads
// all it reads of `streams` before its first write and no other thread reads
// those values, so the new streams may go over the streams.
template <int kInject, bool kNorm, int kSteps, int kStreams>
__global__ void __launch_bounds__(kHcLanes, 3)
    HcInjectNormRowKernel(LiteRtNvidiaHcInjectNormParams p,
                          const uint2* streams, const uint2* __restrict__ sub,
                          const uint2* __restrict__ shared,
                          const void* __restrict__ gate_logit,
                          const uint16_t* __restrict__ inject_logits,
                          const uint2* __restrict__ scale, uint2* streams_out,
                          uint2* __restrict__ normed_out) {
  static_assert(kStreams < kHcGroups, "a warp computes a gate");
  constexpr bool kInjects = kInject != kLiteRtNvidiaHcInjectNone;
  constexpr bool kMoe = kInject == kLiteRtNvidiaHcInjectMoe;
  __shared__ float group_sums[kNorm ? kStreams * kHcGroups : 1];
  // Each stream's injection gate, then the row's shared-expert gate.
  __shared__ float gates[kInjects ? kStreams + 1 : 1];

  const int tid = static_cast<int>(threadIdx.x);
  const size_t row = blockIdx.x;
  const int total4 = p.width >> 2;
  const size_t row_base4 = row * static_cast<size_t>(total4);
  const size_t streams_base4 = row_base4 * kStreams;

  uint2 s_vec[kStreams][kSteps];
  uint2 sub_vec[kInjects ? kSteps : 1];
  uint2 sh_vec[kMoe ? kSteps : 1];
#pragma unroll
  for (int s = 0; s < kSteps; ++s) {
    const int idx4 = tid + s * kHcLanes;
    if (idx4 < total4) {
#pragma unroll
      for (int c = 0; c < kStreams; ++c) {
        const size_t at =
            streams_base4 + static_cast<size_t>(c) * total4 + idx4;
        if constexpr (kInjects) {
          s_vec[c][s] = streams[at];
        } else {
          s_vec[c][s] = __ldg(streams + at);
        }
      }
      if constexpr (kInjects) {
        sub_vec[s] = __ldg(sub + row_base4 + idx4);
      }
      if constexpr (kMoe) {
        sh_vec[s] = __ldg(shared + row_base4 + idx4);
      }
    }
  }

  float inject_gates[kInjects ? kStreams : 1] = {};
  float moe_gate = 0.0f;
  if constexpr (kInjects) {
    // The first thread of warp c computes stream c's gate and that of the
    // next warp the shared expert's: the sigmoids run side by side, also
    // those that take double precision.
    if (tid % kHcWarp == 0) {
      const int warp = tid / kHcWarp;
      if (warp < kStreams) {
        gates[warp] = HcInjectGate(HcBf16ToFloat(
            __ldg(inject_logits + row * static_cast<size_t>(p.logits_stride) +
                  p.logits_offset + warp)));
      }
      if constexpr (kMoe) {
        if (warp == kStreams) {
          const float logit =
              p.gate_logit_fp32 != 0
                  ? HcRound(__ldg(static_cast<const float*>(gate_logit) + row))
                  : HcBf16ToFloat(
                        __ldg(static_cast<const uint16_t*>(gate_logit) + row));
          gates[kStreams] = HcSigmoid(logit);
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < kStreams; ++c) {
      inject_gates[c] = gates[c];
    }
    if constexpr (kMoe) {
      moe_gate = gates[kStreams];
    }
  }

  float lane_sums[kStreams] = {};
#pragma unroll
  for (int s = 0; s < kSteps; ++s) {
    const int idx4 = tid + s * kHcLanes;
    if (idx4 < total4) {
      float4 sv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if constexpr (kInjects) {
        sv = HcUnpackBf16x4(sub_vec[s]);
        if constexpr (kMoe) {
          const float4 shv = HcUnpackBf16x4(sh_vec[s]);
          sv.x = HcMoeSub(sv.x, shv.x, moe_gate);
          sv.y = HcMoeSub(sv.y, shv.y, moe_gate);
          sv.z = HcMoeSub(sv.z, shv.z, moe_gate);
          sv.w = HcMoeSub(sv.w, shv.w, moe_gate);
        }
      }
#pragma unroll
      for (int c = 0; c < kStreams; ++c) {
        float4 v = HcUnpackBf16x4(s_vec[c][s]);
        if constexpr (kInjects) {
          const float gate = inject_gates[c];
          v.x = HcInject(v.x, sv.x, gate);
          v.y = HcInject(v.y, sv.y, gate);
          v.z = HcInject(v.z, sv.z, gate);
          v.w = HcInject(v.w, sv.w, gate);
          const uint2 out_s = HcPackRoundedBf16x4(v.x, v.y, v.z, v.w);
          s_vec[c][s] = out_s;
          if (streams_out != nullptr) {
            streams_out[streams_base4 + static_cast<size_t>(c) * total4 +
                        idx4] = out_s;
          }
        }
        if constexpr (kNorm) {
          lane_sums[c] = HcAddSquares4(lane_sums[c], v);
        }
      }
    }
  }

  if constexpr (kNorm) {
    float totals[kStreams];
    HcSumLanesMulti<kStreams>(lane_sums, group_sums, totals);
    float factors[kStreams];
#pragma unroll
    for (int c = 0; c < kStreams; ++c) {
      factors[c] = HcNormFactor(totals[c], p.width, p.eps);
    }
#pragma unroll
    for (int s = 0; s < kSteps; ++s) {
      const int idx4 = tid + s * kHcLanes;
      if (idx4 < total4) {
#pragma unroll
        for (int c = 0; c < kStreams; ++c) {
          const size_t in_row = static_cast<size_t>(c) * total4 + idx4;
          const float4 v = HcUnpackBf16x4(s_vec[c][s]);
          const float4 sc = HcUnpackBf16x4(__ldg(scale + in_row));
          const float factor = factors[c];
          normed_out[streams_base4 + in_row] = HcPackBits4(
              HcNormed(v.x, factor, sc.x), HcNormed(v.y, factor, sc.y),
              HcNormed(v.z, factor, sc.z), HcNormed(v.w, factor, sc.w));
        }
      }
    }
  }
}

// Scalar fallback for non-multiple-of-4 widths, unaligned buffers, or shapes
// above the register-staged vectorized path. Preserves the exact same 4-wide
// virtual-lane sum order (chunk q -> lane q mod 256) bit for bit.
template <int kThreads>
__global__ void __launch_bounds__(kThreads)
    HcInjectNormGeneralKernel(LiteRtNvidiaHcInjectNormParams p,
                              const uint16_t* streams,
                              const uint16_t* __restrict__ sub,
                              const uint16_t* __restrict__ shared,
                              const void* __restrict__ gate_logit,
                              const uint16_t* __restrict__ inject_logits,
                              const uint16_t* __restrict__ scale,
                              uint16_t* streams_out,
                              uint16_t* __restrict__ normed_out) {
  constexpr int kPerThread = kHcLanes / kThreads;
  extern __shared__ uint16_t staged[];  // [width] with a norm
  __shared__ float group_sums[kHcGroups];
  __shared__ float gates[2];
  const int tid = static_cast<int>(threadIdx.x);
  const size_t row = blockIdx.x / static_cast<unsigned>(p.streams);
  const int stream = static_cast<int>(blockIdx.x % p.streams);
  const size_t row_base = row * static_cast<size_t>(p.width);
  const size_t stream_base =
      (row * static_cast<size_t>(p.streams) + stream) * p.width;
  const bool inject = p.inject != kLiteRtNvidiaHcInjectNone;
  const bool moe = p.inject == kLiteRtNvidiaHcInjectMoe;
  float inject_gate = 0.0f;
  float moe_gate = 0.0f;
  if (inject) {
    if (tid == 0) {
      gates[0] = HcInjectGate(HcBf16ToFloat(__ldg(
          inject_logits + row * static_cast<size_t>(p.logits_stride) +
          p.logits_offset + stream)));
    }
    if (moe && tid == kHcWarp) {
      const float logit =
          p.gate_logit_fp32 != 0
              ? HcRound(__ldg(static_cast<const float*>(gate_logit) + row))
              : HcBf16ToFloat(
                    __ldg(static_cast<const uint16_t*>(gate_logit) + row));
      gates[1] = HcSigmoid(logit);
    }
    __syncthreads();
    inject_gate = gates[0];
    moe_gate = gates[1];
  }
  const int chunks = (p.width + kHcLaneVec - 1) / kHcLaneVec;
  float lane_sums[kPerThread] = {};
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    const int lane_id = tid + i * kThreads;
    for (int q = lane_id; q < chunks; q += kHcLanes) {
      const int base = q * kHcLaneVec;
#pragma unroll
      for (int k = 0; k < kHcLaneVec; ++k) {
        const int j = base + k;
        if (j >= p.width) break;
        uint16_t bits = streams[stream_base + j];
        float value = HcBf16ToFloat(bits);
        if (inject) {
          float sub_value = HcBf16ToFloat(__ldg(sub + row_base + j));
          if (moe) {
            sub_value = HcMoeSub(
                sub_value, HcBf16ToFloat(__ldg(shared + row_base + j)),
                moe_gate);
          }
          value = HcInject(value, sub_value, inject_gate);
          bits = static_cast<uint16_t>(__float_as_uint(value) >> 16);
          if (streams_out != nullptr) streams_out[stream_base + j] = bits;
        }
        if (p.norm != 0) {
          staged[j] = bits;
          lane_sums[i] = HcAddSquare(lane_sums[i], value);
        }
      }
    }
  }
  if (p.norm == 0) return;
  const float factor =
      HcNormFactor(HcSumLanes<kThreads>(lane_sums, group_sums), p.width, p.eps);
  const size_t scale_base = static_cast<size_t>(stream) * p.width;
  for (int j = tid; j < p.width; j += kThreads) {
    normed_out[stream_base + j] = HcNormed(
        HcBf16ToFloat(staged[j]), factor,
        HcBf16ToFloat(__ldg(scale + scale_base + j)));
  }
}

// LiteRtNvidiaSetHcInjectNormThreadsForTest: 128, or anything else for 256.
std::atomic<int32_t> g_threads_for_test{0};

// LiteRtNvidiaSetHcInjectNormGeometryForTest: 1 for a block per stream of a
// row, 2 for a block per row wherever a launch has one, or anything else for
// the launch's own choice.
std::atomic<int32_t> g_geometry_for_test{0};

bool AlignedTo8(const void* ptr) {
  return reinterpret_cast<uintptr_t>(ptr) % sizeof(uint2) == 0;
}

bool BuffersAlignedForVec(const LiteRtNvidiaHcInjectNormParams& p,
                          const LiteRtNvidiaHcInjectNormBuffers& b) {
  if (!AlignedTo8(b.streams)) return false;
  if (p.inject != kLiteRtNvidiaHcInjectNone) {
    if (!AlignedTo8(b.sub)) return false;
    if (b.streams_out != nullptr && !AlignedTo8(b.streams_out)) return false;
    if (p.inject == kLiteRtNvidiaHcInjectMoe && !AlignedTo8(b.shared)) {
      return false;
    }
  }
  if (p.norm != 0 && (!AlignedTo8(b.scale) || !AlignedTo8(b.normed_out))) {
    return false;
  }
  return true;
}

template <int kThreads, int kInject, bool kNorm, int kSteps>
cudaError_t LaunchVecInst(const LiteRtNvidiaHcInjectNormParams& p,
                          const LiteRtNvidiaHcInjectNormBuffers& b,
                          unsigned blocks, cudaStream_t stream) {
  HcInjectNormVecKernel<kThreads, kInject, kNorm, kSteps>
      <<<blocks, kThreads, 0, stream>>>(
          p, static_cast<const uint2*>(b.streams),
          static_cast<const uint2*>(b.sub),
          static_cast<const uint2*>(b.shared), b.gate_logit,
          static_cast<const uint16_t*>(b.inject_logits),
          static_cast<const uint2*>(b.scale),
          static_cast<uint2*>(b.streams_out),
          static_cast<uint2*>(b.normed_out));
  return cudaPeekAtLastError();
}

template <int kThreads, int kSteps>
cudaError_t DispatchVecMode(const LiteRtNvidiaHcInjectNormParams& p,
                            const LiteRtNvidiaHcInjectNormBuffers& b,
                            unsigned blocks, cudaStream_t stream) {
  const bool norm = p.norm != 0;
  if (p.inject == kLiteRtNvidiaHcInjectNone) {
    return LaunchVecInst<kThreads, kLiteRtNvidiaHcInjectNone, true, kSteps>(
        p, b, blocks, stream);
  }
  if (p.inject == kLiteRtNvidiaHcInjectSub) {
    return norm ? LaunchVecInst<kThreads, kLiteRtNvidiaHcInjectSub, true,
                                kSteps>(p, b, blocks, stream)
                : LaunchVecInst<kThreads, kLiteRtNvidiaHcInjectSub, false,
                                kSteps>(p, b, blocks, stream);
  }
  return norm ? LaunchVecInst<kThreads, kLiteRtNvidiaHcInjectMoe, true, kSteps>(
                    p, b, blocks, stream)
              : LaunchVecInst<kThreads, kLiteRtNvidiaHcInjectMoe, false,
                              kSteps>(p, b, blocks, stream);
}

template <int kInject, bool kNorm, int kSteps>
cudaError_t LaunchRowInst(const LiteRtNvidiaHcInjectNormParams& p,
                          const LiteRtNvidiaHcInjectNormBuffers& b,
                          cudaStream_t stream) {
  HcInjectNormRowKernel<kInject, kNorm, kSteps, kHcRowStreams>
      <<<static_cast<unsigned>(p.rows), kHcLanes, 0, stream>>>(
          p, static_cast<const uint2*>(b.streams),
          static_cast<const uint2*>(b.sub),
          static_cast<const uint2*>(b.shared), b.gate_logit,
          static_cast<const uint16_t*>(b.inject_logits),
          static_cast<const uint2*>(b.scale),
          static_cast<uint2*>(b.streams_out),
          static_cast<uint2*>(b.normed_out));
  return cudaPeekAtLastError();
}

template <int kSteps>
cudaError_t DispatchRowMode(const LiteRtNvidiaHcInjectNormParams& p,
                            const LiteRtNvidiaHcInjectNormBuffers& b,
                            cudaStream_t stream) {
  const bool norm = p.norm != 0;
  if (p.inject == kLiteRtNvidiaHcInjectNone) {
    return LaunchRowInst<kLiteRtNvidiaHcInjectNone, true, kSteps>(p, b, stream);
  }
  if (p.inject == kLiteRtNvidiaHcInjectSub) {
    return norm ? LaunchRowInst<kLiteRtNvidiaHcInjectSub, true, kSteps>(p, b,
                                                                        stream)
                : LaunchRowInst<kLiteRtNvidiaHcInjectSub, false, kSteps>(
                      p, b, stream);
  }
  return norm ? LaunchRowInst<kLiteRtNvidiaHcInjectMoe, true, kSteps>(p, b,
                                                                      stream)
              : LaunchRowInst<kLiteRtNvidiaHcInjectMoe, false, kSteps>(p, b,
                                                                       stream);
}

// Whether a launch that the vectorized kernels take is of a block per row:
// one of kHcRowStreams streams no wider than two loads of every lane, of rows
// enough (or as a test has set). A function of the parameters alone.
bool TakesRowBlocks(const LiteRtNvidiaHcInjectNormParams& p) {
  if (p.streams != kHcRowStreams || p.width > 2 * kHcLanes * kHcLaneVec) {
    return false;
  }
  const int32_t geometry = g_geometry_for_test.load(std::memory_order_relaxed);
  if (geometry == 1) return false;
  return geometry == 2 || p.rows >= kHcRowMinRows;
}

template <int kThreads>
cudaError_t Launch(const LiteRtNvidiaHcInjectNormParams& p,
                   const LiteRtNvidiaHcInjectNormBuffers& b,
                   cudaStream_t stream) {
  const auto blocks = static_cast<unsigned>(p.rows) * p.streams;
  if ((p.width & 3) == 0 && BuffersAlignedForVec(p, b)) {
    if constexpr (kThreads == kHcLanes) {
      if (TakesRowBlocks(p)) {
        return p.width <= kHcLanes * kHcLaneVec
                   ? DispatchRowMode<1>(p, b, stream)
                   : DispatchRowMode<2>(p, b, stream);
      }
    }
    if (p.width <= 1 * kHcLanes * kHcLaneVec) {
      return DispatchVecMode<kThreads, 1>(p, b, blocks, stream);
    }
    if (p.width <= 2 * kHcLanes * kHcLaneVec) {
      return DispatchVecMode<kThreads, 2>(p, b, blocks, stream);
    }
    if (p.width <= 4 * kHcLanes * kHcLaneVec) {
      return DispatchVecMode<kThreads, 4>(p, b, blocks, stream);
    }
    if constexpr (kThreads == 256) {
      return DispatchVecMode<256, 8>(p, b, blocks, stream);
    }
  }
  const size_t smem =
      p.norm != 0 ? static_cast<size_t>(p.width) * sizeof(uint16_t) : 0;
  HcInjectNormGeneralKernel<kThreads><<<blocks, kThreads, smem, stream>>>(
      p, static_cast<const uint16_t*>(b.streams),
      static_cast<const uint16_t*>(b.sub),
      static_cast<const uint16_t*>(b.shared), b.gate_logit,
      static_cast<const uint16_t*>(b.inject_logits),
      static_cast<const uint16_t*>(b.scale),
      static_cast<uint16_t*>(b.streams_out),
      static_cast<uint16_t*>(b.normed_out));
  return cudaPeekAtLastError();
}

}  // namespace
}  // namespace litert::nvidia::hc_inject_norm

extern "C" bool LiteRtNvidiaHcInjectNormSupports(
    const LiteRtNvidiaHcInjectNormParams* params) {
  if (params == nullptr) return false;
  const LiteRtNvidiaHcInjectNormParams& p = *params;
  if (p.rows < 1 || p.streams < 1 ||
      p.streams > kLiteRtNvidiaHcInjectNormMaxStreams || p.width < 1 ||
      p.width > kLiteRtNvidiaHcInjectNormMaxWidth) {
    return false;
  }
  // The blocks of a launch, and every element's index, fit 32 and 64 bits.
  if (static_cast<int64_t>(p.rows) * p.streams > INT32_MAX) return false;
  if (p.inject != kLiteRtNvidiaHcInjectNone &&
      p.inject != kLiteRtNvidiaHcInjectSub &&
      p.inject != kLiteRtNvidiaHcInjectMoe) {
    return false;
  }
  if (p.inject == kLiteRtNvidiaHcInjectNone) return p.norm != 0;
  return p.logits_offset >= 0 &&
         static_cast<int64_t>(p.logits_stride) >=
             static_cast<int64_t>(p.logits_offset) + p.streams;
}

extern "C" cudaError_t LiteRtNvidiaLaunchHcInjectNorm(
    const LiteRtNvidiaHcInjectNormParams* params,
    const LiteRtNvidiaHcInjectNormBuffers* buffers, cudaStream_t stream) {
  using namespace litert::nvidia::hc_inject_norm;
  if (!LiteRtNvidiaHcInjectNormSupports(params) || buffers == nullptr) {
    return cudaErrorInvalidValue;
  }
  const LiteRtNvidiaHcInjectNormParams& p = *params;
  const LiteRtNvidiaHcInjectNormBuffers& b = *buffers;
  if (b.streams == nullptr) return cudaErrorInvalidValue;
  if (p.inject != kLiteRtNvidiaHcInjectNone) {
    if (b.sub == nullptr || b.inject_logits == nullptr) {
      return cudaErrorInvalidValue;
    }
    if (p.inject == kLiteRtNvidiaHcInjectMoe &&
        (b.shared == nullptr || b.gate_logit == nullptr)) {
      return cudaErrorInvalidValue;
    }
    // `streams_out` may alias `streams` (in place), never another input.
    if (b.streams_out != nullptr &&
        (b.streams_out == b.sub || b.streams_out == b.inject_logits ||
         (p.inject == kLiteRtNvidiaHcInjectMoe &&
          (b.streams_out == b.shared || b.streams_out == b.gate_logit)) ||
         (p.norm != 0 && b.streams_out == b.scale))) {
      return cudaErrorInvalidValue;
    }
  }
  if (p.norm != 0) {
    // The normed streams are written while the inputs are still read.
    if (b.scale == nullptr || b.normed_out == nullptr ||
        b.normed_out == b.streams || b.normed_out == b.scale ||
        (p.inject != kLiteRtNvidiaHcInjectNone &&
         (b.normed_out == b.sub || b.normed_out == b.inject_logits ||
          b.normed_out == b.streams_out)) ||
        (p.inject == kLiteRtNvidiaHcInjectMoe &&
         (b.normed_out == b.shared || b.normed_out == b.gate_logit))) {
      return cudaErrorInvalidValue;
    }
  } else if (b.streams_out == nullptr) {
    return cudaErrorInvalidValue;  // nothing to compute
  }
  if (g_threads_for_test.load(std::memory_order_relaxed) == 128) {
    return Launch<128>(p, b, stream);
  }
  return Launch<256>(p, b, stream);
}

extern "C" void LiteRtNvidiaSetHcInjectNormThreadsForTest(int32_t threads) {
  litert::nvidia::hc_inject_norm::g_threads_for_test.store(
      threads, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetHcInjectNormGeometryForTest(int32_t geometry) {
  litert::nvidia::hc_inject_norm::g_geometry_for_test.store(
      geometry, std::memory_order_relaxed);
}
