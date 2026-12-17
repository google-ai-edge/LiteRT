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

// The block of gated_delta_block.h in launches around the recurrent update of
// gated_delta.h: the prologue (norms, gates and masks, into the update's
// head-major layout), the valid length of a masked chunk, the update, and the
// gated norm. Everything is FP32.

#include <atomic>
#include <cfloat>
#include <cstddef>
#include <cstdint>

#include <cuda_bf16.h>
#include "litert/vendors/nvidia/trtllm/gated_delta.h"
#include "litert/vendors/nvidia/trtllm/gated_delta_block.h"

namespace {

// A block's threads: four warps, which share the elements of one row of a
// head however many those are.
constexpr int kThreads = 128;
constexpr int kValidThreads = 256;
constexpr int kMaxConvTaps = 16;
// key_dim is 64, 128 or 256 with kThreads = 128: at most 2 elements per thread.
constexpr int kMaxKeyElemsPerThread = 2;
// The widest row of conv_out, zba or proj, in elements.
constexpr int64_t kMaxRowElements = int64_t{1} << 30;
// The rows kernels: a warp a block, which takes the rows of a segment of a
// chunk one after another. A segment of few rows: a chunk of few heads has
// few warps, and waits on each for the rows of its segment in turn.
constexpr int kRowsThreads = 32;
constexpr int kPrologueRowsWarps = 2;
constexpr int kPrologueRowsThreads = kPrologueRowsWarps * kRowsThreads;
constexpr int kSegmentTokens = 8;
// key_dim is at most 256: 8 elements of a row of q or k per lane of that warp.
constexpr int kMaxKeyElemsPerLane = 8;
// The fewest rows of a chunk that takes the rows kernels.
constexpr int kRowsKernelMinTokens = 16;

// LiteRtNvidiaSetGatedDeltaBlockRowsKernelsForTest: 1 never, 2 prologue rows
// kernel for every chunk of several rows, 3 both prologue and epilogue rows
// kernels for every chunk of several rows, anything else (the default) prologue
// rows kernel by kRowsKernelMinTokens with the per-row epilogue.
std::atomic<int32_t> g_rows_kernels_for_test{0};

// LiteRtNvidiaSetGatedDeltaBlockRowsSegmentForTest: the rows of a segment of
// the rows kernels, or anything under 1 for kSegmentTokens.
std::atomic<int32_t> g_rows_segment_for_test{0};

int32_t RowsSegmentTokens() {
  const int32_t tokens =
      g_rows_segment_for_test.load(std::memory_order_relaxed);
  return tokens >= 1 ? tokens : kSegmentTokens;
}

// Whether a fused launch of `tokens` rows takes the prologue rows kernel: a
// function of the row count alone.
bool TakesPrologueRowsKernel(int32_t tokens) {
  const int32_t mode = g_rows_kernels_for_test.load(std::memory_order_relaxed);
  if (mode == 1) return false;
  return tokens >= (mode == 2 || mode == 3 ? 2 : kRowsKernelMinTokens);
}

// The epilogue streams o, z and out with little arithmetic; a block per row
// keeps more warps in flight and spreads the conv_state tail across four times
// as many threads, so the epilogue rows kernel is kept for test parity only.
bool TakesEpilogueRowsKernel(int32_t tokens) {
  return g_rows_kernels_for_test.load(std::memory_order_relaxed) == 3 &&
         tokens >= 2;
}

struct Workspace {
  size_t q, k, v, beta, g, o, valid, update, total;
};

LiteRtNvidiaGatedDeltaParams UpdateParams(
    const LiteRtNvidiaGatedDeltaBlockParams& p) {
  return {p.value_heads, p.key_heads, p.tokens, p.key_dim, p.value_dim};
}

Workspace Layout(const LiteRtNvidiaGatedDeltaBlockParams& p) {
  const auto align = [](size_t bytes) { return (bytes + 255) / 256 * 256; };
  const size_t tokens = p.tokens;
  const size_t keys = tokens * p.key_heads * p.key_dim * sizeof(float);
  const size_t values = tokens * p.value_heads * p.value_dim * sizeof(float);
  const size_t gates = tokens * p.value_heads * sizeof(float);
  Workspace w{};
  w.q = 0;
  w.k = align(w.q + keys);
  w.v = align(w.k + keys);
  w.beta = align(w.v + values);
  w.g = align(w.beta + gates);
  w.o = align(w.g + gates);
  w.valid = align(w.o + values);
  // The update's own workspace, where it takes one.
  w.update = align(w.valid + sizeof(int32_t));
  const LiteRtNvidiaGatedDeltaParams update = UpdateParams(p);
  w.total =
      align(w.update + LiteRtNvidiaGatedDeltaUpdateWorkspaceBytes(&update));
  return w;
}

// The update's workspace within a launch's, or null where it takes none.
void* UpdateWorkspace(const Workspace& w, char* base) {
  return w.total > w.update ? base + w.update : nullptr;
}

// The sum of `x` over a warp's lanes, the same value in every lane.
__device__ __forceinline__ float WarpSum(float x) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    x += __shfl_xor_sync(0xffffffffu, x, offset);
  }
  return x;
}

// The sum of `x` over the block's kThreads threads.
__device__ __forceinline__ float BlockSum(float x, float* scratch) {
  x = WarpSum(x);
  if (threadIdx.x % 32 == 0) scratch[threadIdx.x / 32] = x;
  __syncthreads();
  return scratch[0] + scratch[1] + scratch[2] + scratch[3];
}

// A thread's sum of the squares of a row of q or k with one more of its
// values, a convolution output under the row's scale; the row's factor from
// the sum over all of it; and a normed value. Each is one expression for the
// fused kernels that compute it, so that they compile the same contraction.
__device__ __forceinline__ float AddKeySquare(float squares, float conv_y,
                                              float scale) {
  const float value = conv_y * scale;
  return squares + value * value;
}

__device__ __forceinline__ float KeyFactor(float squares, float eps, bool is_q,
                                           int32_t key_dim) {
  float factor = rsqrtf(squares + eps);
  if (is_q) factor /= sqrtf(static_cast<float>(key_dim));
  return factor;
}

__device__ __forceinline__ float NormedKey(float conv_y, float scale,
                                           float factor) {
  return conv_y * scale * factor;
}

// The same for the output's norm: a thread's sum of the squares of a row of
// a value head with one more of its values, and the row's factor from the sum
// over all of it.
__device__ __forceinline__ float AddOutputSquare(float squares, float x) {
  return squares + x * x;
}

__device__ __forceinline__ float OutputFactor(float squares, int32_t value_dim,
                                              float norm_eps) {
  return rsqrtf(squares / value_dim + norm_eps);
}

__device__ __forceinline__ float RoundToBf16(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float ComputeBeta(float b, float kept) {
  return 1.0f / (1.0f + expf(-b)) * kept;
}

__device__ __forceinline__ float ComputeDecayG(float a_log, float a_plus_dt,
                                               float kept) {
  // softplus(a) as relu(a) + log1p(exp(-|a|)), which no a overflows.
  return -expf(a_log) *
         (fmaxf(a_plus_dt, 0.0f) + log1pf(expf(-fabsf(a_plus_dt)))) * kept;
}

__device__ __forceinline__ float ComputeGatedOutput(float x, float factor,
                                                    float norm_weight, float z,
                                                    int32_t sigmoid_gate,
                                                    bool kept) {
  // sigmoid(z), or silu(z) = z * sigmoid(z).
  const float gate = (sigmoid_gate != 0 ? 1.0f : z) / (1.0f + expf(-z));
  return kept ? x * factor * norm_weight * gate : 0.0f;
}

// grid (tokens, 2 * key_heads + value_heads): row t of one head, the q heads,
// then the k heads, then the v heads with their gates.
__global__ void __launch_bounds__(kThreads) PrologueKernel(
    const float* __restrict__ conv_out, const float* __restrict__ zba,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const float* __restrict__ mask, LiteRtNvidiaGatedDeltaBlockParams p,
    float* __restrict__ q, float* __restrict__ k, float* __restrict__ v,
    float* __restrict__ beta, float* __restrict__ g) {
  __shared__ float scratch[kThreads / 32];
  const int t = blockIdx.x;
  const int group = blockIdx.y;
  const size_t keys = static_cast<size_t>(p.key_heads) * p.key_dim;
  const size_t values = static_cast<size_t>(p.value_heads) * p.value_dim;
  const float kept = mask != nullptr ? mask[t] : 1.0f;
  const float* row = conv_out + static_cast<size_t>(t) * (2 * keys + values);
  if (group < 2 * p.key_heads) {
    // A row of q or k: both l2-normalized, q of its masked values and with
    // 1 / sqrt(key_dim) on top.
    const bool is_q = group < p.key_heads;
    const int head = is_q ? group : group - p.key_heads;
    const float* x = row + static_cast<size_t>(group) * p.key_dim;
    const float scale = is_q ? kept : 1.0f;
    float squares = 0.0f;
    for (int i = threadIdx.x; i < p.key_dim; i += kThreads) {
      const float value = x[i] * scale;
      squares += value * value;
    }
    squares = BlockSum(squares, scratch);
    float factor = rsqrtf(squares + p.eps);
    if (is_q) factor /= sqrtf(static_cast<float>(p.key_dim));
    float* normed =
        (is_q ? q : k) + (static_cast<size_t>(head) * p.tokens + t) * p.key_dim;
    for (int i = threadIdx.x; i < p.key_dim; i += kThreads) {
      normed[i] = x[i] * scale * factor;
    }
    return;
  }
  const int head = group - 2 * p.key_heads;
  const float* x = row + 2 * keys + static_cast<size_t>(head) * p.value_dim;
  float* value = v + (static_cast<size_t>(head) * p.tokens + t) * p.value_dim;
  for (int i = threadIdx.x; i < p.value_dim; i += kThreads) {
    value[i] = x[i];
  }
  if (threadIdx.x == 0) {
    const float* gates =
        zba + static_cast<size_t>(t) * (values + 2 * p.value_heads) + values;
    const float b = gates[head];
    const float a = gates[p.value_heads + head] + dt_bias[head];
    const size_t at = static_cast<size_t>(head) * p.tokens + t;
    beta[at] = ComputeBeta(b, kept);
    g[at] = ComputeDecayG(a_log[head], a, kept);
  }
}

// One block: the valid length the decomposition takes from the mask of a
// chunk, int32(max over t of mask[t] * (t + 1)), which for a mask of zeros
// and ones is the row after the last one it keeps.
__global__ void __launch_bounds__(kValidThreads)
    ValidLengthKernel(const float* __restrict__ mask, int tokens,
                      int32_t* __restrict__ valid_len) {
  __shared__ float partial[kValidThreads / 32];
  float last = -FLT_MAX;
  for (int t = threadIdx.x; t < tokens; t += kValidThreads) {
    last = fmaxf(last, mask[t] * static_cast<float>(t + 1));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    last = fmaxf(last, __shfl_xor_sync(0xffffffffu, last, offset));
  }
  if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = last;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < kValidThreads / 32; ++w) {
      last = fmaxf(last, partial[w]);
    }
    valid_len[0] = static_cast<int32_t>(last);
  }
}

// grid (tokens, value_heads): the gated norm of row t of a head.
__global__ void __launch_bounds__(kThreads)
    EpilogueKernel(const float* __restrict__ o, const float* __restrict__ zba,
                   const float* __restrict__ norm_weight,
                   const float* __restrict__ mask,
                   LiteRtNvidiaGatedDeltaBlockParams p,
                   float* __restrict__ out) {
  __shared__ float scratch[kThreads / 32];
  const int t = blockIdx.x;
  const int head = blockIdx.y;
  const size_t values = static_cast<size_t>(p.value_heads) * p.value_dim;
  const float* x = o + (static_cast<size_t>(head) * p.tokens + t) * p.value_dim;
  float squares = 0.0f;
  for (int i = threadIdx.x; i < p.value_dim; i += kThreads) {
    squares += x[i] * x[i];
  }
  squares = BlockSum(squares, scratch);
  const float factor = rsqrtf(squares / p.value_dim + p.norm_eps);
  const bool kept = mask == nullptr || mask[t] != 0.0f;
  const float* z = zba + static_cast<size_t>(t) * (values + 2 * p.value_heads) +
                   static_cast<size_t>(head) * p.value_dim;
  float* gated = out + static_cast<size_t>(t) * values +
                 static_cast<size_t>(head) * p.value_dim;
  for (int i = threadIdx.x; i < p.value_dim; i += kThreads) {
    gated[i] = ComputeGatedOutput(x[i], factor, norm_weight[i], z[i],
                                  p.sigmoid_gate, kept);
  }
}

LiteRtNvidiaFusedGatedDeltaBlockSplitParams AsSplitParams(
    const LiteRtNvidiaFusedGatedDeltaBlockParams& p) {
  LiteRtNvidiaFusedGatedDeltaBlockSplitParams s{};
  s.block = p.block;
  s.taps = p.taps;
  s.silu = p.silu;
  s.channels_last = p.channels_last;
  s.conv_stride = p.proj_stride;
  s.conv_offset = p.conv_offset;
  s.zba_stride = p.proj_stride;
  s.zba_offset = p.zba_offset;
  return s;
}

__device__ __forceinline__ float FusedConvWindow(
    const __nv_bfloat16* conv_proj, const float* conv_state,
    const LiteRtNvidiaFusedGatedDeltaBlockSplitParams& p, int32_t channels,
    int32_t c, int32_t position) {
  const int32_t history = p.taps - 1;
  if (position < history) {
    return conv_state[litert_nvidia_gated_delta_detail::ShortConvIndex(
        p.channels_last, channels, history, c, position)];
  }
  return __bfloat162float(
      conv_proj[static_cast<size_t>(position - history) * p.conv_stride +
                p.conv_offset + c]);
}

// The short convolution's output at row `t` of channel `c` of a chunk whose
// state is not updated on the way, rounded to BF16.
__device__ __forceinline__ float FusedConvRow(
    const __nv_bfloat16* conv_proj, const float* conv_state,
    const float* __restrict__ conv_weight,
    const LiteRtNvidiaFusedGatedDeltaBlockSplitParams& p, int32_t channels,
    int32_t c, int32_t t) {
  const float y = litert_nvidia_gated_delta_detail::EvalShortConv(
      conv_weight, p.channels_last, channels, p.taps, p.silu, c,
      [&](int32_t j) -> float {
        return FusedConvWindow(conv_proj, conv_state, p, channels, c, t + j);
      });
  return RoundToBf16(y);
}

// grid (tokens, 2 * key_heads + value_heads): fused short conv (with BF16
// rounding to match TensorRT's CastCast) and gated delta block prologue. When
// kUpdateConvState (tokens == 1), each channel belongs to exactly one thread
// in the grid, so that thread updates conv_state in place after reading all
// history taps into registers. When !kUpdateConvState and valid_out != nullptr
// (masked multi-row chunks), CTA (0, 0) also writes the mask's valid length
// into valid_out[0] for the subsequent gated delta update.
template <bool kUpdateConvState, int kKept>
__global__ void __launch_bounds__(kThreads) FusedPrologueKernel(
    const __nv_bfloat16* conv_proj, const __nv_bfloat16* zba_proj,
    const float* conv_state, const float* __restrict__ conv_weight,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const int32_t* __restrict__ valid_len, const float* __restrict__ mask,
    LiteRtNvidiaFusedGatedDeltaBlockSplitParams p, float* __restrict__ q,
    float* __restrict__ k, float* __restrict__ v, float* __restrict__ beta,
    float* __restrict__ g, float* new_conv_state,
    int32_t* __restrict__ valid_out) {
  __shared__ float scratch[kThreads / 32];
  __shared__ float valid_scratch[kThreads / 32];
  const int t = blockIdx.x;
  const int group = blockIdx.y;
  const auto& bp = p.block;
  if constexpr (!kUpdateConvState) {
    if (valid_out != nullptr && t == 0 && group == 0) {
      float last = -FLT_MAX;
      for (int row = threadIdx.x; row < bp.tokens; row += kThreads) {
        last = fmaxf(last, mask[row] * static_cast<float>(row + 1));
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        last = fmaxf(last, __shfl_xor_sync(0xffffffffu, last, offset));
      }
      if (threadIdx.x % 32 == 0) valid_scratch[threadIdx.x / 32] = last;
      __syncthreads();
      if (threadIdx.x == 0) {
        for (int w = 1; w < kThreads / 32; ++w) {
          last = fmaxf(last, valid_scratch[w]);
        }
        valid_out[0] = static_cast<int32_t>(last);
      }
    }
  }
  const size_t keys = static_cast<size_t>(bp.key_heads) * bp.key_dim;
  const size_t values = static_cast<size_t>(bp.value_heads) * bp.value_dim;
  const int32_t channels = static_cast<int32_t>(2 * keys + values);
  const float kept = mask != nullptr ? mask[t] : 1.0f;
  const int32_t history = p.taps - 1;
  int32_t valid = 1;
  if constexpr (kUpdateConvState) {
    if (valid_len != nullptr) {
      valid = min(max(valid_len[0], 0), 1);
    }
  }

  auto eval_conv = [&](int32_t c) -> float {
    if constexpr (kUpdateConvState) {
      float hist[kKept];
      float x0 = 0.0f;
      const float y = litert_nvidia_gated_delta_detail::EvalShortConv(
          conv_weight, p.channels_last, channels, p.taps, p.silu, c,
          [&](int32_t j) -> float {
            if (j < history) {
              const float s =
                  conv_state[litert_nvidia_gated_delta_detail::ShortConvIndex(
                      p.channels_last, channels, history, c, j)];
              hist[j] = s;
              return s;
            }
            x0 = __bfloat162float(conv_proj[p.conv_offset + c]);
            return x0;
          });
      for (int32_t j = 0; j < history; ++j) {
        const float next_val =
            valid == 0 ? hist[j] : (j + 1 < history ? hist[j + 1] : x0);
        new_conv_state[litert_nvidia_gated_delta_detail::ShortConvIndex(
            p.channels_last, channels, history, c, j)] = next_val;
      }
      return RoundToBf16(y);
    } else {
      return FusedConvRow(conv_proj, conv_state, conv_weight, p, channels, c,
                          t);
    }
  };

  if (group < 2 * bp.key_heads) {
    const bool is_q = group < bp.key_heads;
    const int head = is_q ? group : group - bp.key_heads;
    const int32_t c_base = group * bp.key_dim;
    const float scale = is_q ? kept : 1.0f;
    float vals[kMaxKeyElemsPerThread];
    float squares = 0.0f;
    int idx = 0;
    for (int i = threadIdx.x; i < bp.key_dim; i += kThreads, ++idx) {
      const float conv_y = eval_conv(c_base + i);
      vals[idx] = conv_y;
      squares = AddKeySquare(squares, conv_y, scale);
    }
    squares = BlockSum(squares, scratch);
    const float factor = KeyFactor(squares, bp.eps, is_q, bp.key_dim);
    float* normed = (is_q ? q : k) +
                    (static_cast<size_t>(head) * bp.tokens + t) * bp.key_dim;
    idx = 0;
    for (int i = threadIdx.x; i < bp.key_dim; i += kThreads, ++idx) {
      normed[i] = NormedKey(vals[idx], scale, factor);
    }
    return;
  }

  const int head = group - 2 * bp.key_heads;
  const int32_t c_base = static_cast<int32_t>(2 * keys) + head * bp.value_dim;
  float* value = v + (static_cast<size_t>(head) * bp.tokens + t) * bp.value_dim;
  for (int i = threadIdx.x; i < bp.value_dim; i += kThreads) {
    value[i] = eval_conv(c_base + i);
  }
  if (threadIdx.x == 0) {
    const __nv_bfloat16* gates = zba_proj +
                                 static_cast<size_t>(t) * p.zba_stride +
                                 p.zba_offset + values;
    const float b = __bfloat162float(gates[head]);
    const float a =
        __bfloat162float(gates[bp.value_heads + head]) + dt_bias[head];
    const size_t at = static_cast<size_t>(head) * bp.tokens + t;
    beta[at] = ComputeBeta(b, kept);
    g[at] = ComputeDecayG(a_log[head], a, kept);
  }
}

// Preloads the `kHistory` short-convolution inputs before row `first` of
// channel `c` into registers, reading directly from `conv_proj` once `first`
// is past the initial `conv_state` prefix.
template <int kHistory>
__device__ __forceinline__ void PreloadConvWindow(
    const __nv_bfloat16* conv_proj, const float* conv_state,
    const LiteRtNvidiaFusedGatedDeltaBlockSplitParams& p, int32_t channels,
    int32_t c, int32_t first, float (&win)[kHistory]) {
  if (first >= kHistory) {
    const __nv_bfloat16* ptr =
        conv_proj + static_cast<size_t>(first - kHistory) * p.conv_stride +
        p.conv_offset + c;
#pragma unroll
    for (int j = 0; j < kHistory; ++j) {
      win[j] = __bfloat162float(ptr[static_cast<size_t>(j) * p.conv_stride]);
    }
    return;
  }
#pragma unroll
  for (int j = 0; j < kHistory; ++j) {
    win[j] = FusedConvWindow(conv_proj, conv_state, p, channels, c, first + j);
  }
}

// grid (ceil(segments / kPrologueRowsWarps), 2 * key_heads + value_heads),
// kPrologueRowsWarps independent warps a block (no shared memory, no barrier):
// FusedPrologueKernel of a chunk of several rows (no conv_state update), with
// the rows of a segment of one head computed by one warp, one after another.
// When kTaps > 0, each lane holds the kTaps - 1 prior inputs of its channel(s)
// in registers and loads one conv_proj value per token, evaluating the
// convolution with EvalShortConv in the same tap order so the bits match.
// Lane l has the elements l + 32 m of a row: those of thread l of warp m of
// FusedPrologueKernel's block and, for a key_dim of 256, also those 128
// further. Each value is that kernel's expression, and a row's sum of squares
// adds as its BlockSum does: a thread's two values in order, the threads of
// each of its four warps by the same shuffles, then the warps' sums in order.
// So the bits are the same. The warp of segment 0 of group 0 writes the mask's
// valid length into valid_out[0] when that is not null.
template <int kTaps, int kKeyElems,
          int kMinBlocks =
              (kTaps > 0 && kTaps <= 4 && kKeyElems > 0 && kKeyElems <= 4) ? 16
                                                                           : 8>
__global__ void __launch_bounds__(kPrologueRowsThreads, kMinBlocks)
    FusedPrologueRowsKernel(
        const __nv_bfloat16* conv_proj, const __nv_bfloat16* zba_proj,
        const float* conv_state, const float* __restrict__ conv_weight,
        const float* __restrict__ a_log, const float* __restrict__ dt_bias,
        const float* __restrict__ mask,
        LiteRtNvidiaFusedGatedDeltaBlockSplitParams p, float* __restrict__ q,
        float* __restrict__ k, float* __restrict__ v, float* __restrict__ beta,
        float* __restrict__ g, int32_t* __restrict__ valid_out,
        int32_t segment_tokens) {
  const int lane = threadIdx.x & (kRowsThreads - 1);
  const int warp = threadIdx.x / kRowsThreads;
  const int group = blockIdx.y;
  const auto& bp = p.block;
  const int64_t first64 =
      static_cast<int64_t>(blockIdx.x * kPrologueRowsWarps + warp) *
      segment_tokens;
  if (first64 >= bp.tokens) return;
  const int first = static_cast<int>(first64);
  const int end = static_cast<int>(
      min(first64 + segment_tokens, static_cast<int64_t>(bp.tokens)));
  if (valid_out != nullptr && first == 0 && group == 0) {
    // A maximum, which the order of its operands does not change.
    float last = -FLT_MAX;
    for (int row = lane; row < bp.tokens; row += kRowsThreads) {
      last = fmaxf(last, mask[row] * static_cast<float>(row + 1));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      last = fmaxf(last, __shfl_xor_sync(0xffffffffu, last, offset));
    }
    if (lane == 0) valid_out[0] = static_cast<int32_t>(last);
  }
  const size_t keys = static_cast<size_t>(bp.key_heads) * bp.key_dim;
  const size_t values = static_cast<size_t>(bp.value_heads) * bp.value_dim;
  const int32_t channels = static_cast<int32_t>(2 * keys + values);

  if (group < 2 * bp.key_heads) {
    const bool is_q = group < bp.key_heads;
    const int head = is_q ? group : group - bp.key_heads;
    const int32_t c_base = group * bp.key_dim + lane;
    float* normed_head =
        (is_q ? q : k) + static_cast<size_t>(head) * bp.tokens * bp.key_dim;
    if constexpr (kTaps > 0 && kKeyElems > 0) {
      constexpr int kHistory = kTaps > 1 ? kTaps - 1 : 1;
      constexpr int kTapsBound = kTaps > 0 ? kTaps : 1;
      constexpr int kElems = kKeyElems > 0 ? kKeyElems : 1;
      constexpr int kUsedWarps =
          kElems < (kThreads / 32) ? kElems : (kThreads / 32);
      float win[kElems][kHistory];
      float w_reg[kElems][kTapsBound];
#pragma unroll
      for (int m = 0; m < kElems; ++m) {
        const int32_t c = c_base + kRowsThreads * m;
        PreloadConvWindow<kHistory>(conv_proj, conv_state, p, channels, c,
                                    first, win[m]);
#pragma unroll
        for (int j = 0; j < kTapsBound; ++j) {
          w_reg[m][j] =
              conv_weight[litert_nvidia_gated_delta_detail::ShortConvIndex(
                  p.channels_last, channels, kTapsBound, c, j)];
        }
      }
      const __nv_bfloat16* x_row =
          conv_proj + static_cast<size_t>(first) * p.conv_stride +
          p.conv_offset + c_base;
#pragma unroll 1
      for (int t = first; t < end; ++t) {
        const float kept = mask != nullptr ? mask[t] : 1.0f;
        const float scale = is_q ? kept : 1.0f;
        float x_cur[kElems];
#pragma unroll
        for (int m = 0; m < kElems; ++m) {
          x_cur[m] = __bfloat162float(x_row[kRowsThreads * m]);
        }
        x_row += p.conv_stride;
        float vals[kElems];
        // The sums of thread `lane` of each warp of FusedPrologueKernel's
        // block.
        float squares[kThreads / 32] = {};
#pragma unroll
        for (int m = 0; m < kElems; ++m) {
          const float cur = x_cur[m];
          const float y = litert_nvidia_gated_delta_detail::EvalShortConv(
              w_reg[m], /*channels_last=*/0, /*channels=*/1, kTapsBound, p.silu,
              /*c=*/0, [&](int32_t j) -> float {
                return j < kHistory ? win[m][j] : cur;
              });
          if constexpr (kHistory > 1) {
#pragma unroll
            for (int j = 0; j < kHistory - 1; ++j) {
              win[m][j] = win[m][j + 1];
            }
          }
          win[m][kHistory - 1] = cur;
          const float conv_y = RoundToBf16(y);
          vals[m] = conv_y;
          squares[m % (kThreads / 32)] =
              AddKeySquare(squares[m % (kThreads / 32)], conv_y, scale);
        }
#pragma unroll
        for (int w = 0; w < kUsedWarps; ++w) {
          squares[w] = WarpSum(squares[w]);
        }
        const float factor =
            KeyFactor(squares[0] + squares[1] + squares[2] + squares[3], bp.eps,
                      is_q, bp.key_dim);
        float* normed =
            normed_head + static_cast<size_t>(t) * bp.key_dim + lane;
#pragma unroll
        for (int m = 0; m < kElems; ++m) {
          normed[kRowsThreads * m] = NormedKey(vals[m], scale, factor);
        }
      }
    } else {
      const int elems = bp.key_dim / kRowsThreads;
      for (int t = first; t < end; ++t) {
        const float kept = mask != nullptr ? mask[t] : 1.0f;
        const float scale = is_q ? kept : 1.0f;
        float vals[kMaxKeyElemsPerLane];
        // The sums of thread `lane` of each warp of FusedPrologueKernel's
        // block.
        float squares[kThreads / 32] = {};
#pragma unroll
        for (int m = 0; m < kMaxKeyElemsPerLane; ++m) {
          if (m < elems) {
            const float conv_y =
                FusedConvRow(conv_proj, conv_state, conv_weight, p, channels,
                             c_base + kRowsThreads * m, t);
            vals[m] = conv_y;
            squares[m % (kThreads / 32)] =
                AddKeySquare(squares[m % (kThreads / 32)], conv_y, scale);
          }
        }
#pragma unroll
        for (int w = 0; w < kThreads / 32; ++w) {
          squares[w] = WarpSum(squares[w]);
        }
        const float factor =
            KeyFactor(squares[0] + squares[1] + squares[2] + squares[3], bp.eps,
                      is_q, bp.key_dim);
        float* normed =
            normed_head + static_cast<size_t>(t) * bp.key_dim + lane;
#pragma unroll
        for (int m = 0; m < kMaxKeyElemsPerLane; ++m) {
          if (m < elems) {
            normed[kRowsThreads * m] = NormedKey(vals[m], scale, factor);
          }
        }
      }
    }
    return;
  }

  const int head = group - 2 * bp.key_heads;
  const int32_t c_base = static_cast<int32_t>(2 * keys) + head * bp.value_dim;
  float* v_head = v + static_cast<size_t>(head) * bp.tokens * bp.value_dim;
  if constexpr (kTaps > 0) {
    constexpr int kHistory = kTaps > 1 ? kTaps - 1 : 1;
    constexpr int kTapsBound = kTaps > 0 ? kTaps : 1;
#pragma unroll 1
    for (int i = lane; i < bp.value_dim; i += kRowsThreads) {
      const int32_t c = c_base + i;
      float win[kHistory];
      float w_reg[kTapsBound];
      PreloadConvWindow<kHistory>(conv_proj, conv_state, p, channels, c, first,
                                  win);
#pragma unroll
      for (int j = 0; j < kTapsBound; ++j) {
        w_reg[j] = conv_weight[litert_nvidia_gated_delta_detail::ShortConvIndex(
            p.channels_last, channels, kTapsBound, c, j)];
      }
      const __nv_bfloat16* x_ptr =
          conv_proj + static_cast<size_t>(first) * p.conv_stride +
          p.conv_offset + c;
      float* v_ptr = v_head + static_cast<size_t>(first) * bp.value_dim + i;
#pragma unroll 1
      for (int t = first; t < end; ++t) {
        const float x_cur = __bfloat162float(*x_ptr);
        x_ptr += p.conv_stride;
        const float y = litert_nvidia_gated_delta_detail::EvalShortConv(
            w_reg, /*channels_last=*/0, /*channels=*/1, kTapsBound, p.silu,
            /*c=*/0, [&](int32_t j) -> float {
              return j < kHistory ? win[j] : x_cur;
            });
        if constexpr (kHistory > 1) {
#pragma unroll
          for (int j = 0; j < kHistory - 1; ++j) {
            win[j] = win[j + 1];
          }
        }
        win[kHistory - 1] = x_cur;
        *v_ptr = RoundToBf16(y);
        v_ptr += bp.value_dim;
      }
    }
  } else {
    for (int t = first; t < end; ++t) {
      float* value = v_head + static_cast<size_t>(t) * bp.value_dim;
      for (int i = lane; i < bp.value_dim; i += kRowsThreads) {
        value[i] = FusedConvRow(conv_proj, conv_state, conv_weight, p, channels,
                                c_base + i, t);
      }
    }
  }
  const float head_a_log = a_log[head];
  const float head_dt_bias = dt_bias[head];
  for (int t = first + lane; t < end; t += kRowsThreads) {
    const float kept = mask != nullptr ? mask[t] : 1.0f;
    const __nv_bfloat16* gates = zba_proj +
                                 static_cast<size_t>(t) * p.zba_stride +
                                 p.zba_offset + values;
    const float b = __bfloat162float(gates[head]);
    const float a =
        __bfloat162float(gates[bp.value_heads + head]) + head_dt_bias;
    const size_t at = static_cast<size_t>(head) * bp.tokens + t;
    beta[at] = ComputeBeta(b, kept);
    g[at] = ComputeDecayG(head_a_log, a, kept);
  }
}

template <int kTaps>
void LaunchFusedPrologueRowsForTaps(
    dim3 rows_grid, const __nv_bfloat16* conv_proj,
    const __nv_bfloat16* zba_proj, const float* conv_state,
    const float* conv_weight, const float* a_log, const float* dt_bias,
    const float* mask, const LiteRtNvidiaFusedGatedDeltaBlockSplitParams& p,
    float* q, float* k, float* v, float* beta, float* g, int32_t* valid,
    int32_t segment_tokens, cudaStream_t stream) {
  if (p.block.key_dim == 64) {
    FusedPrologueRowsKernel<kTaps, 2>
        <<<rows_grid, kPrologueRowsThreads, 0, stream>>>(
            conv_proj, zba_proj, conv_state, conv_weight, a_log, dt_bias, mask,
            p, q, k, v, beta, g, valid, segment_tokens);
  } else if (p.block.key_dim == 128) {
    FusedPrologueRowsKernel<kTaps, 4>
        <<<rows_grid, kPrologueRowsThreads, 0, stream>>>(
            conv_proj, zba_proj, conv_state, conv_weight, a_log, dt_bias, mask,
            p, q, k, v, beta, g, valid, segment_tokens);
  } else if constexpr (kTaps <= 4) {
    FusedPrologueRowsKernel<kTaps, 8>
        <<<rows_grid, kPrologueRowsThreads, 0, stream>>>(
            conv_proj, zba_proj, conv_state, conv_weight, a_log, dt_bias, mask,
            p, q, k, v, beta, g, valid, segment_tokens);
  } else {
    FusedPrologueRowsKernel<kTaps, 0>
        <<<rows_grid, kPrologueRowsThreads, 0, stream>>>(
            conv_proj, zba_proj, conv_state, conv_weight, a_log, dt_bias, mask,
            p, q, k, v, beta, g, valid, segment_tokens);
  }
}

void LaunchFusedPrologueRows(
    int32_t segments, const __nv_bfloat16* conv_proj,
    const __nv_bfloat16* zba_proj, const float* conv_state,
    const float* conv_weight, const float* a_log, const float* dt_bias,
    const float* mask, const LiteRtNvidiaFusedGatedDeltaBlockSplitParams& p,
    float* q, float* k, float* v, float* beta, float* g, int32_t* valid,
    int32_t segment_tokens, cudaStream_t stream) {
  const int32_t row_blocks =
      (segments + kPrologueRowsWarps - 1) / kPrologueRowsWarps;
  const dim3 rows_grid(row_blocks, 2 * p.block.key_heads + p.block.value_heads);
  switch (p.taps) {
    case 2:
      LaunchFusedPrologueRowsForTaps<2>(rows_grid, conv_proj, zba_proj,
                                        conv_state, conv_weight, a_log, dt_bias,
                                        mask, p, q, k, v, beta, g, valid,
                                        segment_tokens, stream);
      return;
    case 3:
      LaunchFusedPrologueRowsForTaps<3>(rows_grid, conv_proj, zba_proj,
                                        conv_state, conv_weight, a_log, dt_bias,
                                        mask, p, q, k, v, beta, g, valid,
                                        segment_tokens, stream);
      return;
    case 4:
      LaunchFusedPrologueRowsForTaps<4>(rows_grid, conv_proj, zba_proj,
                                        conv_state, conv_weight, a_log, dt_bias,
                                        mask, p, q, k, v, beta, g, valid,
                                        segment_tokens, stream);
      return;
    case 5:
      LaunchFusedPrologueRowsForTaps<5>(rows_grid, conv_proj, zba_proj,
                                        conv_state, conv_weight, a_log, dt_bias,
                                        mask, p, q, k, v, beta, g, valid,
                                        segment_tokens, stream);
      return;
    case 6:
      LaunchFusedPrologueRowsForTaps<6>(rows_grid, conv_proj, zba_proj,
                                        conv_state, conv_weight, a_log, dt_bias,
                                        mask, p, q, k, v, beta, g, valid,
                                        segment_tokens, stream);
      return;
    case 7:
      LaunchFusedPrologueRowsForTaps<7>(rows_grid, conv_proj, zba_proj,
                                        conv_state, conv_weight, a_log, dt_bias,
                                        mask, p, q, k, v, beta, g, valid,
                                        segment_tokens, stream);
      return;
    case 8:
      LaunchFusedPrologueRowsForTaps<8>(rows_grid, conv_proj, zba_proj,
                                        conv_state, conv_weight, a_log, dt_bias,
                                        mask, p, q, k, v, beta, g, valid,
                                        segment_tokens, stream);
      return;
    default:
      FusedPrologueRowsKernel<0, 0>
          <<<rows_grid, kPrologueRowsThreads, 0, stream>>>(
              conv_proj, zba_proj, conv_state, conv_weight, a_log, dt_bias,
              mask, p, q, k, v, beta, g, valid, segment_tokens);
      return;
  }
}

// The short convolution's new state for the channels `first`, `first + step`
// and on, in one thread: the taps - 1 rows from the valid length on of the
// window (the old state, then the rows of conv_proj), each channel's read
// into registers before any of it is written, so the new state may be the
// old one's buffer.
template <int kKept>
__device__ __forceinline__ void FusedConvStateTail(
    const __nv_bfloat16* conv_proj, const float* conv_state,
    const int32_t* __restrict__ valid_len,
    const LiteRtNvidiaFusedGatedDeltaBlockSplitParams& p, int32_t first,
    int32_t step, float* new_conv_state) {
  const auto& bp = p.block;
  const size_t keys = static_cast<size_t>(bp.key_heads) * bp.key_dim;
  const size_t values = static_cast<size_t>(bp.value_heads) * bp.value_dim;
  const int32_t channels = static_cast<int32_t>(2 * keys + values);
  const int32_t history = p.taps - 1;
  int32_t valid = bp.tokens;
  if (valid_len != nullptr) {
    valid = min(max(valid_len[0], 0), bp.tokens);
  }
  for (int32_t c = first; c < channels; c += step) {
    float kept_hist[kKept];
    for (int32_t j = 0; j < history; ++j) {
      kept_hist[j] =
          FusedConvWindow(conv_proj, conv_state, p, channels, c, valid + j);
    }
    for (int32_t j = 0; j < history; ++j) {
      new_conv_state[litert_nvidia_gated_delta_detail::ShortConvIndex(
          p.channels_last, channels, history, c, j)] = kept_hist[j];
    }
  }
}

// Same as FusedConvStateTail, additionally writing per-row short-conv window
// snapshots from `old_hist ++ bf16_as_fp32(conv_proj)` before overwriting
// `new_conv_state` in place.
template <int kKept>
__device__ __forceinline__ void FusedConvStateTailWithRowStates(
    const __nv_bfloat16* conv_proj, const float* conv_state,
    const int32_t* __restrict__ valid_len,
    const LiteRtNvidiaFusedGatedDeltaBlockSplitParams& p, int32_t first,
    int32_t step, float* new_conv_state,
    const LiteRtNvidiaRowStateOutputs& conv_row_states) {
  const auto& bp = p.block;
  const size_t keys = static_cast<size_t>(bp.key_heads) * bp.key_dim;
  const size_t values = static_cast<size_t>(bp.value_heads) * bp.value_dim;
  const int32_t channels = static_cast<int32_t>(2 * keys + values);
  const int32_t history = p.taps - 1;
  int32_t valid = bp.tokens;
  if (valid_len != nullptr) {
    valid = min(max(valid_len[0], 0), bp.tokens);
  }
  for (int32_t c = first; c < channels; c += step) {
    float old_hist[kKept];
    for (int32_t j = 0; j < history; ++j) {
      old_hist[j] = conv_state[litert_nvidia_gated_delta_detail::ShortConvIndex(
          p.channels_last, channels, history, c, j)];
    }
    auto window_at = [&](int32_t pos) -> float {
      if (pos < history) return old_hist[pos];
      return __bfloat162float(
          conv_proj[static_cast<size_t>(pos - history) * p.conv_stride +
                    p.conv_offset + c]);
    };
    for (int32_t rs = 0; rs < conv_row_states.count; ++rs) {
      const int32_t begin = conv_row_states.steps[rs];
      float* dst = conv_row_states.ptrs[rs];
      for (int32_t j = 0; j < history; ++j) {
        dst[litert_nvidia_gated_delta_detail::ShortConvIndex(
            p.channels_last, channels, history, c, j)] = window_at(begin + j);
      }
    }
    for (int32_t j = 0; j < history; ++j) {
      new_conv_state[litert_nvidia_gated_delta_detail::ShortConvIndex(
          p.channels_last, channels, history, c, j)] = window_at(valid + j);
    }
  }
}

__device__ __forceinline__ void FusedEpilogueNormRow(
    const float* __restrict__ o, const __nv_bfloat16* zba_proj,
    const float* __restrict__ norm_weight, const float* __restrict__ mask,
    const LiteRtNvidiaFusedGatedDeltaBlockSplitParams& p, int t, int head,
    float* scratch, __nv_bfloat16* __restrict__ out) {
  const auto& bp = p.block;
  const size_t values = static_cast<size_t>(bp.value_heads) * bp.value_dim;
  const float* x =
      o + (static_cast<size_t>(head) * bp.tokens + t) * bp.value_dim;
  float squares = 0.0f;
  for (int i = threadIdx.x; i < bp.value_dim; i += kThreads) {
    squares = AddOutputSquare(squares, x[i]);
  }
  squares = BlockSum(squares, scratch);
  const float factor = OutputFactor(squares, bp.value_dim, bp.norm_eps);
  const bool kept = mask == nullptr || mask[t] != 0.0f;
  const __nv_bfloat16* z = zba_proj + static_cast<size_t>(t) * p.zba_stride +
                           p.zba_offset +
                           static_cast<size_t>(head) * bp.value_dim;
  __nv_bfloat16* gated = out + static_cast<size_t>(t) * values +
                         static_cast<size_t>(head) * bp.value_dim;
  for (int i = threadIdx.x; i < bp.value_dim; i += kThreads) {
    const float value =
        ComputeGatedOutput(x[i], factor, norm_weight[i], __bfloat162float(z[i]),
                           bp.sigmoid_gate, kept);
    gated[i] = __float2bfloat16_rn(value);
  }
}

__device__ __forceinline__ void FusedEpilogueNormSegment(
    const float* __restrict__ o, const __nv_bfloat16* zba_proj,
    const float* __restrict__ norm_weight, const float* __restrict__ mask,
    const LiteRtNvidiaFusedGatedDeltaBlockSplitParams& p, int first, int end,
    int head, int lane, __nv_bfloat16* __restrict__ out) {
  const auto& bp = p.block;
  const size_t values = static_cast<size_t>(bp.value_heads) * bp.value_dim;
  for (int t = first; t < end; ++t) {
    const float* x =
        o + (static_cast<size_t>(head) * bp.tokens + t) * bp.value_dim;
    // The sums of thread `lane` of each warp of FusedEpilogueKernel's block.
    float squares[kThreads / 32] = {};
    for (int base = lane; base < bp.value_dim; base += kThreads) {
#pragma unroll
      for (int w = 0; w < kThreads / 32; ++w) {
        const int i = base + kRowsThreads * w;
        if (i < bp.value_dim) squares[w] = AddOutputSquare(squares[w], x[i]);
      }
    }
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) {
      squares[w] = WarpSum(squares[w]);
    }
    const float factor =
        OutputFactor(squares[0] + squares[1] + squares[2] + squares[3],
                     bp.value_dim, bp.norm_eps);
    const bool kept = mask == nullptr || mask[t] != 0.0f;
    const __nv_bfloat16* z = zba_proj + static_cast<size_t>(t) * p.zba_stride +
                             p.zba_offset +
                             static_cast<size_t>(head) * bp.value_dim;
    __nv_bfloat16* gated = out + static_cast<size_t>(t) * values +
                           static_cast<size_t>(head) * bp.value_dim;
    for (int i = lane; i < bp.value_dim; i += kRowsThreads) {
      const float value = ComputeGatedOutput(
          x[i], factor, norm_weight[i], __bfloat162float(z[i]),
          bp.sigmoid_gate, kept);
      gated[i] = __float2bfloat16_rn(value);
    }
  }
}

// grid (tokens, value_heads): gated norm reading BF16 z from zba_proj and
// writing BF16 out with round-to-nearest-even. When kUpdateConvState
// (tokens > 1), the token-0 CTAs also update new_conv_state in place (each
// channel is read into registers before writing, stream-ordered after
// FusedPrologueKernel finished reading the old conv_state).
template <bool kUpdateConvState, int kKept>
__global__ void __launch_bounds__(kThreads)
    FusedEpilogueKernel(const float* __restrict__ o,
                        const __nv_bfloat16* conv_proj,
                        const __nv_bfloat16* zba_proj,
                        const float* conv_state,
                        const float* __restrict__ norm_weight,
                        const int32_t* __restrict__ valid_len,
                        const float* __restrict__ mask,
                        LiteRtNvidiaFusedGatedDeltaBlockSplitParams p,
                        __nv_bfloat16* __restrict__ out,
                        float* new_conv_state) {
  __shared__ float scratch[kThreads / 32];
  const int t = blockIdx.x;
  const int head = blockIdx.y;
  FusedEpilogueNormRow(o, zba_proj, norm_weight, mask, p, t, head, scratch,
                       out);
  if constexpr (kUpdateConvState) {
    if (t == 0) {
      FusedConvStateTail<kKept>(
          conv_proj, conv_state, valid_len, p,
          head * kThreads + static_cast<int32_t>(threadIdx.x),
          p.block.value_heads * kThreads, new_conv_state);
    }
  }
}

// grid (ceil(tokens / segment_tokens), value_heads), a warp a block:
// FusedEpilogueKernel<true, kKept> of a chunk of several rows, with the rows
// of a segment of one head computed by one warp, one after another, without
// shared memory or a barrier.
template <int kKept>
__global__ void __launch_bounds__(kRowsThreads)
    FusedEpilogueRowsKernel(const float* __restrict__ o,
                            const __nv_bfloat16* conv_proj,
                            const __nv_bfloat16* zba_proj,
                            const float* conv_state,
                            const float* __restrict__ norm_weight,
                            const int32_t* __restrict__ valid_len,
                            const float* __restrict__ mask,
                            LiteRtNvidiaFusedGatedDeltaBlockSplitParams p,
                            __nv_bfloat16* __restrict__ out,
                            float* new_conv_state, int32_t segment_tokens) {
  const int lane = threadIdx.x;
  const int head = blockIdx.y;
  const int first = blockIdx.x * segment_tokens;
  const int end = min(first + segment_tokens, p.block.tokens);
  FusedEpilogueNormSegment(o, zba_proj, norm_weight, mask, p, first, end, head,
                           lane, out);
  if (first == 0) {
    FusedConvStateTail<kKept>(conv_proj, conv_state, valid_len, p,
                              head * kRowsThreads + lane,
                              p.block.value_heads * kRowsThreads,
                              new_conv_state);
  }
}

template <int kKept>
__global__ void __launch_bounds__(kThreads)
    FusedEpilogueWithRowStatesKernel(
        const float* __restrict__ o, const __nv_bfloat16* conv_proj,
        const __nv_bfloat16* zba_proj, const float* conv_state,
        const float* __restrict__ norm_weight,
        const int32_t* __restrict__ valid_len, const float* __restrict__ mask,
        LiteRtNvidiaFusedGatedDeltaBlockSplitParams p,
        __nv_bfloat16* __restrict__ out, float* new_conv_state,
        LiteRtNvidiaRowStateOutputs conv_row_states) {
  __shared__ float scratch[kThreads / 32];
  const int t = blockIdx.x;
  const int head = blockIdx.y;
  FusedEpilogueNormRow(o, zba_proj, norm_weight, mask, p, t, head, scratch,
                       out);
  if (t == 0) {
    FusedConvStateTailWithRowStates<kKept>(
        conv_proj, conv_state, valid_len, p,
        head * kThreads + static_cast<int32_t>(threadIdx.x),
        p.block.value_heads * kThreads, new_conv_state, conv_row_states);
  }
}

template <int kKept>
__global__ void __launch_bounds__(kRowsThreads)
    FusedEpilogueRowsWithRowStatesKernel(
        const float* __restrict__ o, const __nv_bfloat16* conv_proj,
        const __nv_bfloat16* zba_proj, const float* conv_state,
        const float* __restrict__ norm_weight,
        const int32_t* __restrict__ valid_len, const float* __restrict__ mask,
        LiteRtNvidiaFusedGatedDeltaBlockSplitParams p,
        __nv_bfloat16* __restrict__ out, float* new_conv_state,
        LiteRtNvidiaRowStateOutputs conv_row_states, int32_t segment_tokens) {
  const int lane = threadIdx.x;
  const int head = blockIdx.y;
  const int first = blockIdx.x * segment_tokens;
  const int end = min(first + segment_tokens, p.block.tokens);
  FusedEpilogueNormSegment(o, zba_proj, norm_weight, mask, p, first, end, head,
                           lane, out);
  if (first == 0) {
    FusedConvStateTailWithRowStates<kKept>(
        conv_proj, conv_state, valid_len, p, head * kRowsThreads + lane,
        p.block.value_heads * kRowsThreads, new_conv_state, conv_row_states);
  }
}

bool ValidateFusedRowStates(const LiteRtNvidiaRowStateOutputs* conv_rs,
                            const LiteRtNvidiaRowStateOutputs* rec_rs,
                            int32_t tokens, const void* conv_state,
                            const void* new_conv_state, const void* state,
                            const void* new_state, const void* out) {
  auto check_one = [&](const LiteRtNvidiaRowStateOutputs* rs,
                       int32_t max_step) {
    if (rs == nullptr) return true;
    if (rs->count < 0 || rs->count > kLiteRtNvidiaMaxRowStateOutputs) {
      return false;
    }
    for (int32_t i = 0; i < rs->count; ++i) {
      const void* ptr = rs->ptrs[i];
      if (ptr == nullptr || rs->steps[i] < 0 || rs->steps[i] > max_step ||
          ptr == conv_state || ptr == new_conv_state || ptr == state ||
          ptr == new_state || ptr == out) {
        return false;
      }
      for (int32_t j = 0; j < i; ++j) {
        if (ptr == rs->ptrs[j]) return false;
      }
    }
    return true;
  };
  if (!check_one(conv_rs, tokens) || !check_one(rec_rs, tokens - 1)) {
    return false;
  }
  if (conv_rs != nullptr && rec_rs != nullptr) {
    for (int32_t i = 0; i < conv_rs->count; ++i) {
      for (int32_t j = 0; j < rec_rs->count; ++j) {
        if (conv_rs->ptrs[i] == rec_rs->ptrs[j]) return false;
      }
    }
  }
  return true;
}

}  // namespace

extern "C" bool LiteRtNvidiaGatedDeltaBlockSupports(
    const LiteRtNvidiaGatedDeltaBlockParams* p) {
  if (p == nullptr || !(p->eps >= 0.0f) || !(p->norm_eps >= 0.0f)) {
    return false;
  }
  const LiteRtNvidiaGatedDeltaParams update = {
      p->value_heads, p->key_heads, p->tokens, p->key_dim, p->value_dim};
  if (!LiteRtNvidiaGatedDeltaSupports(&update)) return false;
  // A head per block along the grid's second dimension, and row offsets that
  // fit the kernels' arithmetic.
  const int64_t keys = static_cast<int64_t>(p->key_heads) * p->key_dim;
  const int64_t values = static_cast<int64_t>(p->value_heads) * p->value_dim;
  return 2 * static_cast<int64_t>(p->key_heads) + p->value_heads <= 65535 &&
         2 * keys + values <= kMaxRowElements;
}

extern "C" size_t LiteRtNvidiaGatedDeltaBlockWorkspaceBytes(
    const LiteRtNvidiaGatedDeltaBlockParams* params) {
  if (!LiteRtNvidiaGatedDeltaBlockSupports(params)) return 0;
  return Layout(*params).total;
}

extern "C" cudaError_t LiteRtNvidiaLaunchGatedDeltaBlock(
    const LiteRtNvidiaGatedDeltaBlockParams* params, const float* conv_out,
    const float* zba, const float* a_log, const float* dt_bias,
    const float* norm_weight, const float* state, const float* mask, float* out,
    float* new_state, void* workspace, cudaStream_t stream) {
  if (!LiteRtNvidiaGatedDeltaBlockSupports(params) || conv_out == nullptr ||
      zba == nullptr || a_log == nullptr || dt_bias == nullptr ||
      norm_weight == nullptr || state == nullptr || out == nullptr ||
      new_state == nullptr || workspace == nullptr) {
    return cudaErrorInvalidValue;
  }
  const LiteRtNvidiaGatedDeltaBlockParams& p = *params;
  const Workspace w = Layout(p);
  char* base = static_cast<char*>(workspace);
  float* q = reinterpret_cast<float*>(base + w.q);
  float* k = reinterpret_cast<float*>(base + w.k);
  float* v = reinterpret_cast<float*>(base + w.v);
  float* beta = reinterpret_cast<float*>(base + w.beta);
  float* g = reinterpret_cast<float*>(base + w.g);
  float* o = reinterpret_cast<float*>(base + w.o);
  PrologueKernel<<<dim3(p.tokens, 2 * p.key_heads + p.value_heads), kThreads, 0,
                   stream>>>(conv_out, zba, a_log, dt_bias, mask, p, q, k, v,
                             beta, g);
  // The decomposition gives the update a valid length for a masked chunk
  // only: a masked single row goes by its zeroed query and gates.
  const int32_t* valid_len = nullptr;
  if (mask != nullptr && p.tokens > 1) {
    int32_t* valid = reinterpret_cast<int32_t*>(base + w.valid);
    ValidLengthKernel<<<1, kValidThreads, 0, stream>>>(mask, p.tokens, valid);
    valid_len = valid;
  }
  const LiteRtNvidiaGatedDeltaParams update = UpdateParams(p);
  const cudaError_t status = LiteRtNvidiaLaunchGatedDeltaUpdateWithWorkspace(
      &update, q, k, v, beta, g, state, valid_len, o, new_state,
      UpdateWorkspace(w, base), stream);
  if (status != cudaSuccess) return status;
  EpilogueKernel<<<dim3(p.tokens, p.value_heads), kThreads, 0, stream>>>(
      o, zba, norm_weight, mask, p, out);
  return cudaPeekAtLastError();
}

extern "C" bool LiteRtNvidiaFusedGatedDeltaBlockSplitSupports(
    const LiteRtNvidiaFusedGatedDeltaBlockSplitParams* p) {
  if (p == nullptr || !LiteRtNvidiaGatedDeltaBlockSupports(&p->block)) {
    return false;
  }
  const auto& bp = p->block;
  const int64_t keys = static_cast<int64_t>(bp.key_heads) * bp.key_dim;
  const int64_t values = static_cast<int64_t>(bp.value_heads) * bp.value_dim;
  const int64_t channels = 2 * keys + values;
  const int64_t zba_width = values + 2 * static_cast<int64_t>(bp.value_heads);
  const LiteRtNvidiaShortConvParams conv = {static_cast<int32_t>(channels),
                                            bp.tokens, p->taps, p->silu,
                                            p->channels_last};
  if (!LiteRtNvidiaShortConvSupports(&conv)) return false;
  if (p->conv_stride < 1 || p->conv_stride > kMaxRowElements ||
      p->zba_stride < 1 || p->zba_stride > kMaxRowElements) {
    return false;
  }
  return p->conv_offset >= 0 &&
         static_cast<int64_t>(p->conv_offset) + channels <= p->conv_stride &&
         p->zba_offset >= 0 &&
         static_cast<int64_t>(p->zba_offset) + zba_width <= p->zba_stride;
}

extern "C" size_t LiteRtNvidiaFusedGatedDeltaBlockSplitWorkspaceBytes(
    const LiteRtNvidiaFusedGatedDeltaBlockSplitParams* params) {
  if (!LiteRtNvidiaFusedGatedDeltaBlockSplitSupports(params)) return 0;
  return Layout(params->block).total;
}

extern "C" cudaError_t LiteRtNvidiaLaunchFusedGatedDeltaBlockSplit(
    const LiteRtNvidiaFusedGatedDeltaBlockSplitParams* params,
    const void* conv_proj, const void* zba_proj, const float* conv_state,
    const float* conv_weight, const float* a_log, const float* dt_bias,
    const float* norm_weight, const float* state, const int32_t* valid_len,
    const float* mask, void* out, float* new_conv_state, float* new_state,
    void* workspace, cudaStream_t stream) {
  if (!LiteRtNvidiaFusedGatedDeltaBlockSplitSupports(params) ||
      conv_proj == nullptr || zba_proj == nullptr || conv_state == nullptr ||
      conv_weight == nullptr || a_log == nullptr || dt_bias == nullptr ||
      norm_weight == nullptr || state == nullptr || out == nullptr ||
      new_conv_state == nullptr || new_state == nullptr ||
      workspace == nullptr) {
    return cudaErrorInvalidValue;
  }
  const LiteRtNvidiaFusedGatedDeltaBlockSplitParams& p = *params;
  const auto& bp = p.block;
  const Workspace w = Layout(bp);
  char* base = static_cast<char*>(workspace);
  float* q = reinterpret_cast<float*>(base + w.q);
  float* k = reinterpret_cast<float*>(base + w.k);
  float* v = reinterpret_cast<float*>(base + w.v);
  float* beta = reinterpret_cast<float*>(base + w.beta);
  float* g = reinterpret_cast<float*>(base + w.g);
  float* o = reinterpret_cast<float*>(base + w.o);
  const auto* typed_conv_proj = static_cast<const __nv_bfloat16*>(conv_proj);
  const auto* typed_zba_proj = static_cast<const __nv_bfloat16*>(zba_proj);
  const dim3 prologue_grid(bp.tokens, 2 * bp.key_heads + bp.value_heads);
  const bool prologue_rows = TakesPrologueRowsKernel(bp.tokens);
  const bool epilogue_rows = TakesEpilogueRowsKernel(bp.tokens);
  const int32_t segment_tokens = RowsSegmentTokens();
  const int32_t segments = (bp.tokens + segment_tokens - 1) / segment_tokens;
  const int32_t* valid_out = nullptr;
  if (bp.tokens == 1) {
    if (p.taps <= 8) {
      FusedPrologueKernel<true, 8><<<prologue_grid, kThreads, 0, stream>>>(
          typed_conv_proj, typed_zba_proj, conv_state, conv_weight, a_log,
          dt_bias, valid_len, mask, p, q, k, v, beta, g, new_conv_state,
          /*valid_out=*/nullptr);
    } else {
      FusedPrologueKernel<true, kMaxConvTaps>
          <<<prologue_grid, kThreads, 0, stream>>>(
              typed_conv_proj, typed_zba_proj, conv_state, conv_weight, a_log,
              dt_bias, valid_len, mask, p, q, k, v, beta, g, new_conv_state,
              /*valid_out=*/nullptr);
    }
  } else {
    int32_t* valid =
        mask != nullptr ? reinterpret_cast<int32_t*>(base + w.valid) : nullptr;
    if (prologue_rows) {
      LaunchFusedPrologueRows(segments, typed_conv_proj, typed_zba_proj,
                              conv_state, conv_weight, a_log, dt_bias, mask, p,
                              q, k, v, beta, g, valid, segment_tokens, stream);
    } else {
      FusedPrologueKernel<false, 1><<<prologue_grid, kThreads, 0, stream>>>(
          typed_conv_proj, typed_zba_proj, conv_state, conv_weight, a_log,
          dt_bias, valid_len, mask, p, q, k, v, beta, g, new_conv_state, valid);
    }
    valid_out = valid;
  }
  cudaError_t status = cudaPeekAtLastError();
  if (status != cudaSuccess) return status;
  const LiteRtNvidiaGatedDeltaParams update = UpdateParams(bp);
  status = LiteRtNvidiaLaunchGatedDeltaUpdateWithWorkspace(
      &update, q, k, v, beta, g, state, valid_out, o, new_state,
      UpdateWorkspace(w, base), stream);
  if (status != cudaSuccess) return status;
  const dim3 epilogue_grid(bp.tokens, bp.value_heads);
  if (bp.tokens == 1) {
    FusedEpilogueKernel<false, 1><<<epilogue_grid, kThreads, 0, stream>>>(
        o, typed_conv_proj, typed_zba_proj, conv_state, norm_weight, valid_len,
        mask, p, static_cast<__nv_bfloat16*>(out), new_conv_state);
  } else if (epilogue_rows) {
    const dim3 rows_grid(segments, bp.value_heads);
    if (p.taps <= 8) {
      FusedEpilogueRowsKernel<8><<<rows_grid, kRowsThreads, 0, stream>>>(
          o, typed_conv_proj, typed_zba_proj, conv_state, norm_weight,
          valid_len, mask, p, static_cast<__nv_bfloat16*>(out),
          new_conv_state, segment_tokens);
    } else {
      FusedEpilogueRowsKernel<kMaxConvTaps>
          <<<rows_grid, kRowsThreads, 0, stream>>>(
              o, typed_conv_proj, typed_zba_proj, conv_state, norm_weight,
              valid_len, mask, p, static_cast<__nv_bfloat16*>(out),
              new_conv_state, segment_tokens);
    }
  } else if (p.taps <= 8) {
    FusedEpilogueKernel<true, 8><<<epilogue_grid, kThreads, 0, stream>>>(
        o, typed_conv_proj, typed_zba_proj, conv_state, norm_weight, valid_len,
        mask, p, static_cast<__nv_bfloat16*>(out), new_conv_state);
  } else {
    FusedEpilogueKernel<true, kMaxConvTaps>
        <<<epilogue_grid, kThreads, 0, stream>>>(
            o, typed_conv_proj, typed_zba_proj, conv_state, norm_weight,
            valid_len, mask, p, static_cast<__nv_bfloat16*>(out),
            new_conv_state);
  }
  return cudaPeekAtLastError();
}

extern "C" cudaError_t LiteRtNvidiaLaunchFusedGatedDeltaBlockSplitWithRowStates(
    const LiteRtNvidiaFusedGatedDeltaBlockSplitParams* params,
    const void* conv_proj, const void* zba_proj, const float* conv_state,
    const float* conv_weight, const float* a_log, const float* dt_bias,
    const float* norm_weight, const float* state, const int32_t* valid_len,
    const float* mask, void* out, float* new_conv_state, float* new_state,
    const LiteRtNvidiaRowStateOutputs* conv_row_states,
    const LiteRtNvidiaRowStateOutputs* rec_row_states, void* workspace,
    cudaStream_t stream) {
  const bool has_conv_rs =
      conv_row_states != nullptr && conv_row_states->count > 0;
  const bool has_rec_rs =
      rec_row_states != nullptr && rec_row_states->count > 0;
  if (!has_conv_rs && !has_rec_rs) {
    if ((conv_row_states != nullptr && conv_row_states->count < 0) ||
        (rec_row_states != nullptr && rec_row_states->count < 0)) {
      return cudaErrorInvalidValue;
    }
    return LiteRtNvidiaLaunchFusedGatedDeltaBlockSplit(
        params, conv_proj, zba_proj, conv_state, conv_weight, a_log, dt_bias,
        norm_weight, state, valid_len, mask, out, new_conv_state, new_state,
        workspace, stream);
  }
  if (!LiteRtNvidiaFusedGatedDeltaBlockSplitSupports(params) ||
      conv_proj == nullptr || zba_proj == nullptr || conv_state == nullptr ||
      conv_weight == nullptr || a_log == nullptr || dt_bias == nullptr ||
      norm_weight == nullptr || state == nullptr || out == nullptr ||
      new_conv_state == nullptr || new_state == nullptr ||
      workspace == nullptr ||
      !ValidateFusedRowStates(conv_row_states, rec_row_states,
                              params->block.tokens, conv_state, new_conv_state,
                              state, new_state, out)) {
    return cudaErrorInvalidValue;
  }
  const LiteRtNvidiaFusedGatedDeltaBlockSplitParams& p = *params;
  const auto& bp = p.block;
  const Workspace w = Layout(bp);
  char* base = static_cast<char*>(workspace);
  float* q = reinterpret_cast<float*>(base + w.q);
  float* k = reinterpret_cast<float*>(base + w.k);
  float* v = reinterpret_cast<float*>(base + w.v);
  float* beta = reinterpret_cast<float*>(base + w.beta);
  float* g = reinterpret_cast<float*>(base + w.g);
  float* o = reinterpret_cast<float*>(base + w.o);
  const auto* typed_conv_proj = static_cast<const __nv_bfloat16*>(conv_proj);
  const auto* typed_zba_proj = static_cast<const __nv_bfloat16*>(zba_proj);
  const dim3 prologue_grid(bp.tokens, 2 * bp.key_heads + bp.value_heads);
  const bool prologue_rows = TakesPrologueRowsKernel(bp.tokens);
  const bool epilogue_rows = TakesEpilogueRowsKernel(bp.tokens);
  const int32_t segment_tokens = RowsSegmentTokens();
  const int32_t segments = (bp.tokens + segment_tokens - 1) / segment_tokens;
  const int32_t* valid_out = nullptr;
  const bool conv_in_prologue = bp.tokens == 1 && !has_conv_rs;
  if (conv_in_prologue) {
    if (p.taps <= 8) {
      FusedPrologueKernel<true, 8><<<prologue_grid, kThreads, 0, stream>>>(
          typed_conv_proj, typed_zba_proj, conv_state, conv_weight, a_log,
          dt_bias, valid_len, mask, p, q, k, v, beta, g, new_conv_state,
          /*valid_out=*/nullptr);
    } else {
      FusedPrologueKernel<true, kMaxConvTaps>
          <<<prologue_grid, kThreads, 0, stream>>>(
              typed_conv_proj, typed_zba_proj, conv_state, conv_weight, a_log,
              dt_bias, valid_len, mask, p, q, k, v, beta, g, new_conv_state,
              /*valid_out=*/nullptr);
    }
  } else {
    int32_t* valid =
        mask != nullptr ? reinterpret_cast<int32_t*>(base + w.valid) : nullptr;
    if (prologue_rows) {
      LaunchFusedPrologueRows(segments, typed_conv_proj, typed_zba_proj,
                              conv_state, conv_weight, a_log, dt_bias, mask, p,
                              q, k, v, beta, g, valid, segment_tokens, stream);
    } else {
      FusedPrologueKernel<false, 1><<<prologue_grid, kThreads, 0, stream>>>(
          typed_conv_proj, typed_zba_proj, conv_state, conv_weight, a_log,
          dt_bias, valid_len, mask, p, q, k, v, beta, g, new_conv_state, valid);
    }
    valid_out = valid;
  }
  cudaError_t status = cudaPeekAtLastError();
  if (status != cudaSuccess) return status;
  const LiteRtNvidiaGatedDeltaParams update = UpdateParams(bp);
  status = LiteRtNvidiaLaunchGatedDeltaUpdateWithRowStates(
      &update, q, k, v, beta, g, state, valid_out, o, new_state,
      has_rec_rs ? rec_row_states : nullptr, UpdateWorkspace(w, base), stream);
  if (status != cudaSuccess) return status;
  const dim3 epilogue_grid(bp.tokens, bp.value_heads);
  if (conv_in_prologue) {
    FusedEpilogueKernel<false, 1><<<epilogue_grid, kThreads, 0, stream>>>(
        o, typed_conv_proj, typed_zba_proj, conv_state, norm_weight, valid_len,
        mask, p, static_cast<__nv_bfloat16*>(out), new_conv_state);
  } else if (has_conv_rs) {
    if (epilogue_rows) {
      const dim3 rows_grid(segments, bp.value_heads);
      if (p.taps <= 8) {
        FusedEpilogueRowsWithRowStatesKernel<8>
            <<<rows_grid, kRowsThreads, 0, stream>>>(
                o, typed_conv_proj, typed_zba_proj, conv_state, norm_weight,
                valid_len, mask, p, static_cast<__nv_bfloat16*>(out),
                new_conv_state, *conv_row_states, segment_tokens);
      } else {
        FusedEpilogueRowsWithRowStatesKernel<kMaxConvTaps>
            <<<rows_grid, kRowsThreads, 0, stream>>>(
                o, typed_conv_proj, typed_zba_proj, conv_state, norm_weight,
                valid_len, mask, p, static_cast<__nv_bfloat16*>(out),
                new_conv_state, *conv_row_states, segment_tokens);
      }
    } else if (p.taps <= 8) {
      FusedEpilogueWithRowStatesKernel<8><<<epilogue_grid, kThreads, 0, stream>>>(
          o, typed_conv_proj, typed_zba_proj, conv_state, norm_weight,
          valid_len, mask, p, static_cast<__nv_bfloat16*>(out), new_conv_state,
          *conv_row_states);
    } else {
      FusedEpilogueWithRowStatesKernel<kMaxConvTaps>
          <<<epilogue_grid, kThreads, 0, stream>>>(
              o, typed_conv_proj, typed_zba_proj, conv_state, norm_weight,
              valid_len, mask, p, static_cast<__nv_bfloat16*>(out),
              new_conv_state, *conv_row_states);
    }
  } else if (epilogue_rows) {
    const dim3 rows_grid(segments, bp.value_heads);
    if (p.taps <= 8) {
      FusedEpilogueRowsKernel<8><<<rows_grid, kRowsThreads, 0, stream>>>(
          o, typed_conv_proj, typed_zba_proj, conv_state, norm_weight,
          valid_len, mask, p, static_cast<__nv_bfloat16*>(out), new_conv_state,
          segment_tokens);
    } else {
      FusedEpilogueRowsKernel<kMaxConvTaps>
          <<<rows_grid, kRowsThreads, 0, stream>>>(
              o, typed_conv_proj, typed_zba_proj, conv_state, norm_weight,
              valid_len, mask, p, static_cast<__nv_bfloat16*>(out),
              new_conv_state, segment_tokens);
    }
  } else if (p.taps <= 8) {
    FusedEpilogueKernel<true, 8><<<epilogue_grid, kThreads, 0, stream>>>(
        o, typed_conv_proj, typed_zba_proj, conv_state, norm_weight, valid_len,
        mask, p, static_cast<__nv_bfloat16*>(out), new_conv_state);
  } else {
    FusedEpilogueKernel<true, kMaxConvTaps>
        <<<epilogue_grid, kThreads, 0, stream>>>(
            o, typed_conv_proj, typed_zba_proj, conv_state, norm_weight,
            valid_len, mask, p, static_cast<__nv_bfloat16*>(out),
            new_conv_state);
  }
  return cudaPeekAtLastError();
}

extern "C" bool LiteRtNvidiaFusedGatedDeltaBlockSupports(
    const LiteRtNvidiaFusedGatedDeltaBlockParams* p) {
  if (p == nullptr) return false;
  const LiteRtNvidiaFusedGatedDeltaBlockSplitParams split = AsSplitParams(*p);
  return LiteRtNvidiaFusedGatedDeltaBlockSplitSupports(&split);
}

extern "C" size_t LiteRtNvidiaFusedGatedDeltaBlockWorkspaceBytes(
    const LiteRtNvidiaFusedGatedDeltaBlockParams* params) {
  if (params == nullptr) return 0;
  const LiteRtNvidiaFusedGatedDeltaBlockSplitParams split =
      AsSplitParams(*params);
  return LiteRtNvidiaFusedGatedDeltaBlockSplitWorkspaceBytes(&split);
}

extern "C" cudaError_t LiteRtNvidiaLaunchFusedGatedDeltaBlock(
    const LiteRtNvidiaFusedGatedDeltaBlockParams* params, const void* proj,
    const float* conv_state, const float* conv_weight, const float* a_log,
    const float* dt_bias, const float* norm_weight, const float* state,
    const int32_t* valid_len, const float* mask, void* out,
    float* new_conv_state, float* new_state, void* workspace,
    cudaStream_t stream) {
  if (params == nullptr) return cudaErrorInvalidValue;
  const LiteRtNvidiaFusedGatedDeltaBlockSplitParams split =
      AsSplitParams(*params);
  return LiteRtNvidiaLaunchFusedGatedDeltaBlockSplit(
      &split, proj, proj, conv_state, conv_weight, a_log, dt_bias, norm_weight,
      state, valid_len, mask, out, new_conv_state, new_state, workspace,
      stream);
}

extern "C" cudaError_t LiteRtNvidiaLaunchFusedGatedDeltaBlockWithRowStates(
    const LiteRtNvidiaFusedGatedDeltaBlockParams* params, const void* proj,
    const float* conv_state, const float* conv_weight, const float* a_log,
    const float* dt_bias, const float* norm_weight, const float* state,
    const int32_t* valid_len, const float* mask, void* out,
    float* new_conv_state, float* new_state,
    const LiteRtNvidiaRowStateOutputs* conv_row_states,
    const LiteRtNvidiaRowStateOutputs* rec_row_states, void* workspace,
    cudaStream_t stream) {
  if (params == nullptr) return cudaErrorInvalidValue;
  const LiteRtNvidiaFusedGatedDeltaBlockSplitParams split =
      AsSplitParams(*params);
  return LiteRtNvidiaLaunchFusedGatedDeltaBlockSplitWithRowStates(
      &split, proj, proj, conv_state, conv_weight, a_log, dt_bias, norm_weight,
      state, valid_len, mask, out, new_conv_state, new_state, conv_row_states,
      rec_row_states, workspace, stream);
}

extern "C" void LiteRtNvidiaSetGatedDeltaBlockRowsKernelsForTest(
    int32_t mode) {
  g_rows_kernels_for_test.store(mode, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetGatedDeltaBlockRowsSegmentForTest(
    int32_t tokens) {
  g_rows_segment_for_test.store(tokens, std::memory_order_relaxed);
}
