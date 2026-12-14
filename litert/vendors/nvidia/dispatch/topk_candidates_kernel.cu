// Copyright 2026 The ODML Authors. Licensed under the Apache License, Version 2.0.

#include "litert/vendors/nvidia/dispatch/topk_candidates_kernel.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <limits>

#include "cuda_fp16.h"

namespace {

constexpr int kThreads = 1024;
constexpr int kMaxK = 1024;
constexpr int kBins = 256;

// An order-preserving key: a larger float gives a larger key. The two zeros
// get one key (the CPU sampler's comparisons hold them equal). A NaN's key
// is whatever its bits give; the kernel flags the row instead.
__device__ __forceinline__ uint32_t FloatKey(float value) {
  if (value == 0.0f) value = 0.0f;
  const uint32_t bits = __float_as_uint(value);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ float KeyFloat(uint32_t key) {
  return __uint_as_float((key & 0x80000000u) ? (key & 0x7fffffffu) : ~key);
}

__device__ __forceinline__ float ReadLogit(float value) { return value; }
__device__ __forceinline__ float ReadLogit(__half value) {
  return __half2float(value);
}

// Row `blockIdx.x` with one block: radix select of the k-th largest key,
// compaction of the k candidates, bitonic sort (key descending, index
// ascending: the CPU sampler's order), and the candidates written out.
template <typename T>
__global__ void __launch_bounds__(kThreads)
    TopKCandidatesKernel(const T* logits, size_t count, int k, int32_t* ids,
                         float* values, int32_t* flags) {
  __shared__ uint32_t hist[kBins];
  __shared__ uint32_t cand_keys[kMaxK];
  __shared__ int32_t cand_idx[kMaxK];
  __shared__ uint32_t warp_totals[32];
  __shared__ uint32_t s_prefix, s_mask, s_remaining, s_equal, s_count;
  __shared__ int s_nan;

  const T* row = logits + static_cast<size_t>(blockIdx.x) * count;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  // 1. Radix select, 8 bits per pass from the top: the key of the k-th
  // largest element, and how many of the elements equal to it are needed.
  // The first pass also looks for NaNs.
  if (tid == 0) {
    s_prefix = 0;
    s_mask = 0;
    s_remaining = static_cast<uint32_t>(k);
    s_equal = 0;
    s_nan = 0;
  }
  __syncthreads();
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (tid < kBins) hist[tid] = 0;
    __syncthreads();
    const uint32_t prefix = s_prefix;
    const uint32_t mask = s_mask;
    bool nan_seen = false;
    for (size_t i = tid; i < count; i += kThreads) {
      const float value = ReadLogit(row[i]);
      if (shift == 24) nan_seen |= isnan(value);
      const uint32_t key = FloatKey(value);
      if ((key & mask) == prefix) {
        atomicAdd(&hist[(key >> shift) & 0xffu], 1u);
      }
    }
    if (shift == 24 && __any_sync(0xffffffffu, nan_seen) && lane == 0) {
      s_nan = 1;
    }
    __syncthreads();
    if (tid == 0) {
      uint32_t remaining = s_remaining;
      int bin = kBins - 1;
      for (; bin > 0; --bin) {
        if (hist[bin] >= remaining) break;
        remaining -= hist[bin];
      }
      s_remaining = remaining;
      s_prefix = prefix | (static_cast<uint32_t>(bin) << shift);
      s_mask = mask | (0xffu << shift);
      s_equal = hist[bin];
      s_count = 0;
    }
    __syncthreads();
  }
  const uint32_t threshold = s_prefix;
  const uint32_t needed_equal = s_remaining;
  const uint32_t n_above = static_cast<uint32_t>(k) - needed_equal;
  const bool take_all_equal = s_equal == needed_equal;

  // 2. Compaction: every element above the threshold, and the elements equal
  // to it (all of them when they are exactly the ones needed; else the
  // needed number of them in index order).
  for (size_t i = tid; i < count; i += kThreads) {
    const uint32_t key = FloatKey(ReadLogit(row[i]));
    if (key > threshold || (take_all_equal && key == threshold)) {
      const uint32_t slot = atomicAdd(&s_count, 1u);
      if (slot < static_cast<uint32_t>(kMaxK)) {
        cand_keys[slot] = key;
        cand_idx[slot] = static_cast<int32_t>(i);
      }
    }
  }
  __syncthreads();
  bool consistent =
      s_count == (take_all_equal ? static_cast<uint32_t>(k) : n_above);
  if (!take_all_equal) {
    uint32_t taken = 0;
    for (size_t start = 0; start < count && taken < needed_equal;
         start += kThreads) {
      const size_t i = start + tid;
      const bool flag = i < count && FloatKey(ReadLogit(row[i])) == threshold;
      const unsigned ballot = __ballot_sync(0xffffffffu, flag);
      const uint32_t warp_rank = __popc(ballot & ((1u << lane) - 1u));
      if (lane == 0) warp_totals[warp] = __popc(ballot);
      __syncthreads();
      uint32_t warp_base = 0;
      uint32_t chunk_total = 0;
      for (int w = 0; w < 32; ++w) {
        if (w < warp) warp_base += warp_totals[w];
        chunk_total += warp_totals[w];
      }
      if (flag) {
        const uint32_t rank = taken + warp_base + warp_rank;
        if (rank < needed_equal) {
          cand_keys[n_above + rank] = threshold;
          cand_idx[n_above + rank] = static_cast<int32_t>(i);
        }
      }
      taken += chunk_total;
      __syncthreads();
    }
    consistent = consistent && taken >= needed_equal;
  }

  // 3. Bitonic sort of the k candidates, padded to a power of two with
  // entries that sort last.
  int n = 1;
  while (n < k) n <<= 1;
  if (tid >= k && tid < n) {
    cand_keys[tid] = 0;
    cand_idx[tid] = INT32_MAX;
  }
  __syncthreads();
  for (int size = 2; size <= n; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const int partner = tid ^ stride;
      if (tid < n && partner > tid) {
        const uint32_t ka = cand_keys[tid], kb = cand_keys[partner];
        const int32_t ia = cand_idx[tid], ib = cand_idx[partner];
        const bool a_first = ka > kb || (ka == kb && ia < ib);
        const bool b_first = kb > ka || (kb == ka && ib < ia);
        const bool swap = ((tid & size) == 0) ? b_first : a_first;
        if (swap) {
          cand_keys[tid] = kb;
          cand_keys[partner] = ka;
          cand_idx[tid] = ib;
          cand_idx[partner] = ia;
        }
      }
      __syncthreads();
    }
  }

  // 4. The candidates, and the row's flags.
  if (tid < k) {
    const size_t out = static_cast<size_t>(blockIdx.x) * k + tid;
    ids[out] = cand_idx[tid];
    values[out] = KeyFloat(cand_keys[tid]);
  }
  if (tid == 0) {
    flags[blockIdx.x] = (s_nan ? kLiteRtNvidiaTopKCandidatesNaN : 0) |
                        (consistent ? 0 : kLiteRtNvidiaTopKCandidatesInconsistent);
  }
}

template <typename T>
cudaError_t Launch(const T* logits, size_t rows, size_t count, int k,
                   int32_t* ids, float* values, int32_t* flags,
                   cudaStream_t stream) {
  if (logits == nullptr || ids == nullptr || values == nullptr ||
      flags == nullptr || rows == 0 || count == 0 ||
      rows > static_cast<size_t>(INT_MAX) ||
      count > static_cast<size_t>(INT_MAX) || k < 1 || k > kMaxK ||
      static_cast<size_t>(k) > count) {
    return cudaErrorInvalidValue;
  }
  TopKCandidatesKernel<T><<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(
      logits, count, k, ids, values, flags);
  return cudaPeekAtLastError();
}

constexpr int kStage1Threads = 256;
constexpr int kStage2SmallThreads = 256;
constexpr int kStage2LargeThreads = 1024;
constexpr int kMaxTiles = 64;
constexpr int kRadixBins = 256;
constexpr size_t kWorkspaceAlign = 256;

size_t AlignUp(size_t bytes, size_t alignment) {
  return (bytes + alignment - 1) / alignment * alignment;
}

bool ValidTopKArgs(size_t rows, size_t count, int k) {
  return rows != 0 && count != 0 && rows <= static_cast<size_t>(INT_MAX) &&
         count <= static_cast<size_t>(INT_MAX) && k >= 1 && k <= kMaxK &&
         static_cast<size_t>(k) <= count;
}

int TiledTileCount(size_t count, int k) {
  const size_t min_tile =
      std::max<size_t>(size_t{4096}, static_cast<size_t>(k) * 4);
  const size_t raw_tiles = count / min_tile;
  if (raw_tiles <= 1) return 1;
  return static_cast<int>(
      std::min<size_t>(raw_tiles, static_cast<size_t>(kMaxTiles)));
}

__device__ __forceinline__ uint64_t CompositeKey(uint32_t float_key,
                                                 uint32_t index) {
  return (static_cast<uint64_t>(float_key) << 32) |
         static_cast<uint64_t>(~index);
}

template <int kI>
struct ConstInt {
  static constexpr int value = kI;
};

template <int kN, int kI = 0, typename Fn>
__device__ __forceinline__ void StaticFor(Fn&& fn) {
  if constexpr (kI < kN) {
    fn(ConstInt<kI>{});
    StaticFor<kN, kI + 1>(fn);
  }
}

// Warp-aggregated histogram increment. All 32 lanes in a warp must invoke
// this together (uniform control flow).
__device__ __forceinline__ void AddRadixBin(uint32_t* hist, uint32_t bin,
                                            bool active) {
  const unsigned active_mask = __ballot_sync(0xffffffffu, active);
  if (active_mask == 0u || !active) return;
  const unsigned peers = __match_any_sync(active_mask, bin);
  const int leader = __ffs(peers) - 1;
  if ((static_cast<int>(threadIdx.x) & 31) == leader) {
    atomicAdd(&hist[bin], static_cast<uint32_t>(__popc(peers)));
  }
}

// Parallel descending scan of `hist[0..256)` to find the bin containing the
// `*s_remaining`-th largest element and update the radix prefix/mask.
// Works for any block size that is a multiple of 256 (256 or 1024).
__device__ __forceinline__ void SelectRadixBin256(
    const uint32_t* hist, uint32_t* warp_totals, uint32_t* s_remaining,
    uint32_t* s_prefix, uint32_t* s_mask, uint32_t* s_equal, uint32_t* s_count,
    int shift) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  // Read shared state before the first barrier so only the winning thread
  // writes it after the barrier (no read/write race).
  const uint32_t remaining = *s_remaining;
  const uint32_t prefix = *s_prefix;
  const uint32_t mask = *s_mask;

  uint32_t h = 0;
  uint32_t warp_incl = 0;
  if (tid < kRadixBins) {
    h = hist[(kRadixBins - 1) - tid];
    warp_incl = h;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const uint32_t other = __shfl_up_sync(0xffffffffu, warp_incl, offset);
      if (lane >= offset) warp_incl += other;
    }
    if (lane == 31) warp_totals[warp] = warp_incl;
  }
  __syncthreads();

  if (tid < kRadixBins) {
    uint32_t block_excl = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (w < warp) block_excl += warp_totals[w];
    }
    const uint32_t incl = block_excl + warp_incl;
    const uint32_t excl = incl - h;
    if (excl < remaining && incl >= remaining) {
      const int bin = (kRadixBins - 1) - tid;
      *s_remaining = remaining - excl;
      *s_prefix = prefix | (static_cast<uint32_t>(bin) << shift);
      *s_mask = mask | (0xffu << shift);
      *s_equal = h;
      *s_count = 0;
    } else if (tid == kRadixBins - 1 && incl < remaining) {
      *s_equal = 0;
      *s_count = 0;
    }
  }
  __syncthreads();
}

// Stage 1: grid (tiles, rows), 256 threads. Each block selects the k largest
// elements of its contiguous tile in (FloatKey desc, index asc) order and
// writes their unique 64-bit composites into `candidates`. When kRegIters > 0,
// all tile keys are loaded once into registers.
template <typename T, int kRegIters>
__global__ void __launch_bounds__(kStage1Threads)
    TopKCandidatesTiledStage1Kernel(const T* logits, size_t count, int k,
                                    int tiles, uint64_t* candidates,
                                    int32_t* tile_flags) {
  __shared__ uint32_t hist[kRadixBins];
  __shared__ uint32_t warp_totals[kStage1Threads / 32];
  __shared__ uint32_t s_prefix, s_mask, s_remaining, s_equal, s_count;
  __shared__ int s_nan;

  const int tile = static_cast<int>(blockIdx.x);
  const size_t row_idx = static_cast<size_t>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const size_t tile_begin = static_cast<size_t>(
      (static_cast<uint64_t>(count) * static_cast<uint64_t>(tile)) /
      static_cast<uint64_t>(tiles));
  const size_t tile_end = static_cast<size_t>(
      (static_cast<uint64_t>(count) * static_cast<uint64_t>(tile + 1)) /
      static_cast<uint64_t>(tiles));
  const size_t chunk = tile_end - tile_begin;
  const size_t full_iters = (chunk + kStage1Threads - 1) / kStage1Threads;
  const T* row = logits + row_idx * count + tile_begin;
  uint64_t* out = candidates +
                  (row_idx * static_cast<size_t>(tiles) + tile) *
                      static_cast<size_t>(k);

  if (tid == 0) {
    s_prefix = 0;
    s_mask = 0;
    s_remaining = static_cast<uint32_t>(k);
    s_equal = 0;
    s_count = 0;
    s_nan = 0;
  }
  hist[tid] = 0;
  __syncthreads();

  constexpr int kRegArray = kRegIters > 0 ? kRegIters : 1;
  uint32_t reg_keys[kRegArray];

  // Pass 0 (bits 31..24) + NaN detection.
  bool nan_seen = false;
  if constexpr (kRegIters > 0) {
    StaticFor<kRegIters>([&](auto idx) {
      constexpr int iter = decltype(idx)::value;
      const size_t offset = static_cast<size_t>(iter) * kStage1Threads + tid;
      const bool in_bounds = offset < chunk;
      uint32_t key = 0;
      if (in_bounds) {
        const float value = ReadLogit(row[offset]);
        nan_seen |= isnan(value);
        key = FloatKey(value);
      }
      reg_keys[iter] = key;
      AddRadixBin(hist, (key >> 24) & 0xffu, in_bounds);
    });
  } else {
    for (size_t iter = 0; iter < full_iters; ++iter) {
      const size_t offset = iter * kStage1Threads + tid;
      const bool in_bounds = offset < chunk;
      uint32_t key = 0;
      if (in_bounds) {
        const float value = ReadLogit(row[offset]);
        nan_seen |= isnan(value);
        key = FloatKey(value);
      }
      AddRadixBin(hist, (key >> 24) & 0xffu, in_bounds);
    }
  }
  if (__any_sync(0xffffffffu, nan_seen) && lane == 0) {
    s_nan = 1;
  }
  __syncthreads();
  SelectRadixBin256(hist, warp_totals, &s_remaining, &s_prefix, &s_mask,
                    &s_equal, &s_count, 24);

  // Passes 1..3 (bits 23..16, 15..8, 7..0) with early exit on exact cut.
  for (int shift = 16; shift >= 0; shift -= 8) {
    if (s_equal == s_remaining) break;
    hist[tid] = 0;
    __syncthreads();
    const uint32_t prefix = s_prefix;
    const uint32_t mask = s_mask;
    if constexpr (kRegIters > 0) {
      StaticFor<kRegIters>([&](auto idx) {
        constexpr int iter = decltype(idx)::value;
        const size_t offset = static_cast<size_t>(iter) * kStage1Threads + tid;
        const bool in_bounds = offset < chunk;
        const uint32_t key = reg_keys[iter];
        AddRadixBin(hist, (key >> shift) & 0xffu,
                    in_bounds && ((key & mask) == prefix));
      });
    } else {
      for (size_t iter = 0; iter < full_iters; ++iter) {
        const size_t offset = iter * kStage1Threads + tid;
        const bool in_bounds = offset < chunk;
        uint32_t key = 0;
        if (in_bounds) key = FloatKey(ReadLogit(row[offset]));
        AddRadixBin(hist, (key >> shift) & 0xffu,
                    in_bounds && ((key & mask) == prefix));
      }
    }
    __syncthreads();
    SelectRadixBin256(hist, warp_totals, &s_remaining, &s_prefix, &s_mask,
                      &s_equal, &s_count, shift);
  }

  const uint32_t threshold = s_prefix;
  const uint32_t needed_equal = s_remaining;
  const uint32_t n_above = static_cast<uint32_t>(k) - needed_equal;
  const bool take_all_equal = (s_equal == needed_equal);

  // Compaction of elements strictly above threshold (or >= on exact/early-exit).
  auto compact_item = [&](size_t offset, bool in_bounds, uint32_t key) {
    const bool take =
        in_bounds && (take_all_equal ? (key >= threshold) : (key > threshold));
    const unsigned mask_take = __ballot_sync(0xffffffffu, take);
    if (mask_take != 0u) {
      uint32_t warp_base = 0;
      if (lane == 0) {
        warp_base =
            atomicAdd(&s_count, static_cast<uint32_t>(__popc(mask_take)));
      }
      warp_base = __shfl_sync(0xffffffffu, warp_base, 0);
      if (take) {
        const uint32_t slot =
            warp_base +
            static_cast<uint32_t>(__popc(mask_take & ((1u << lane) - 1u)));
        if (slot < static_cast<uint32_t>(k)) {
          out[slot] =
              CompositeKey(key, static_cast<uint32_t>(tile_begin + offset));
        }
      }
    }
  };

  if constexpr (kRegIters > 0) {
    StaticFor<kRegIters>([&](auto idx) {
      constexpr int iter = decltype(idx)::value;
      const size_t offset = static_cast<size_t>(iter) * kStage1Threads + tid;
      compact_item(offset, offset < chunk, reg_keys[iter]);
    });
  } else {
    for (size_t iter = 0; iter < full_iters; ++iter) {
      const size_t offset = iter * kStage1Threads + tid;
      const bool in_bounds = offset < chunk;
      const uint32_t key = in_bounds ? FloatKey(ReadLogit(row[offset])) : 0;
      compact_item(offset, in_bounds, key);
    }
  }
  __syncthreads();
  bool consistent =
      (s_count == (take_all_equal ? static_cast<uint32_t>(k) : n_above));

  // Ties at threshold: take the lowest indices within this contiguous tile.
  if (!take_all_equal) {
    uint32_t taken = 0;
    auto tie_step = [&](size_t offset, bool in_bounds, uint32_t key) {
      const bool flag = in_bounds && key == threshold;
      const unsigned ballot = __ballot_sync(0xffffffffu, flag);
      const uint32_t warp_rank =
          static_cast<uint32_t>(__popc(ballot & ((1u << lane) - 1u)));
      if (lane == 0) warp_totals[warp] = static_cast<uint32_t>(__popc(ballot));
      __syncthreads();
      uint32_t warp_base = 0;
      uint32_t chunk_total = 0;
      for (int w = 0; w < kStage1Threads / 32; ++w) {
        if (w < warp) warp_base += warp_totals[w];
        chunk_total += warp_totals[w];
      }
      if (flag) {
        const uint32_t rank = taken + warp_base + warp_rank;
        if (rank < needed_equal) {
          out[n_above + rank] = CompositeKey(
              threshold, static_cast<uint32_t>(tile_begin + offset));
        }
      }
      taken += chunk_total;
      __syncthreads();
    };
    if constexpr (kRegIters > 0) {
      StaticFor<kRegIters>([&](auto idx) {
        constexpr int iter = decltype(idx)::value;
        if (taken < needed_equal) {
          const size_t offset =
              static_cast<size_t>(iter) * kStage1Threads + tid;
          tie_step(offset, offset < chunk, reg_keys[iter]);
        }
      });
    } else {
      for (size_t iter = 0; iter < full_iters && taken < needed_equal; ++iter) {
        const size_t offset = iter * kStage1Threads + tid;
        const bool in_bounds = offset < chunk;
        const uint32_t key = in_bounds ? FloatKey(ReadLogit(row[offset])) : 0;
        tie_step(offset, in_bounds, key);
      }
    }
    consistent = consistent && (taken >= needed_equal);
  }

  if (tid == 0) {
    tile_flags[row_idx * static_cast<size_t>(tiles) + tile] =
        (s_nan ? kLiteRtNvidiaTopKCandidatesNaN : 0) |
        (consistent ? 0 : kLiteRtNvidiaTopKCandidatesInconsistent);
  }
}

// Stage 2: grid (rows), `kBlockThreads` (256 for k <= 256, 1024 for k <= 1024).
// Selects the k largest composites out of `tiles * k` candidates per row,
// bitonic-sorts them in (key desc, index asc) order, and writes ids, values
// and flags.
template <int kBlockThreads, int kRegIters>
__global__ void __launch_bounds__(kBlockThreads)
    TopKCandidatesTiledStage2Kernel(const uint64_t* candidates,
                                    const int32_t* tile_flags, int tiles, int k,
                                    int32_t* ids, float* values,
                                    int32_t* flags) {
  __shared__ uint32_t hist[kRadixBins];
  __shared__ uint32_t cand_keys[kBlockThreads];
  __shared__ int32_t cand_idx[kBlockThreads];
  __shared__ uint32_t warp_totals[8];
  __shared__ uint32_t s_prefix, s_mask, s_remaining, s_equal, s_count;
  __shared__ int s_tile_flags;

  const size_t row_idx = static_cast<size_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const size_t total =
      static_cast<size_t>(tiles) * static_cast<size_t>(k);
  const size_t full_iters = (total + kBlockThreads - 1) / kBlockThreads;
  const uint64_t* in = candidates + row_idx * total;
  const int32_t* row_tile_flags =
      tile_flags + row_idx * static_cast<size_t>(tiles);

  if (tid == 0) {
    s_prefix = 0;
    s_mask = 0;
    s_remaining = static_cast<uint32_t>(k);
    s_equal = 0;
    s_count = 0;
    s_tile_flags = 0;
  }
  if (tid < kRadixBins) hist[tid] = 0;
  __syncthreads();

  if (tid < tiles) {
    const int f = row_tile_flags[tid];
    if (f != 0) atomicOr(&s_tile_flags, f);
  }

  constexpr int kRegArray = kRegIters > 0 ? kRegIters : 1;
  uint32_t reg_keys[kRegArray];
  uint32_t reg_inv_idx[kRegArray];

  // Pass 0 on FloatKey (bits 31..24).
  if constexpr (kRegIters > 0) {
    StaticFor<kRegIters>([&](auto idx) {
      constexpr int iter = decltype(idx)::value;
      const size_t offset = static_cast<size_t>(iter) * kBlockThreads + tid;
      const bool in_bounds = offset < total;
      uint32_t key = 0;
      uint32_t inv_idx = 0;
      if (in_bounds) {
        const uint64_t comp = in[offset];
        key = static_cast<uint32_t>(comp >> 32);
        inv_idx = static_cast<uint32_t>(comp & 0xffffffffu);
      }
      reg_keys[iter] = key;
      reg_inv_idx[iter] = inv_idx;
      AddRadixBin(hist, (key >> 24) & 0xffu, in_bounds);
    });
  } else {
    for (size_t iter = 0; iter < full_iters; ++iter) {
      const size_t offset = iter * kBlockThreads + tid;
      const bool in_bounds = offset < total;
      uint32_t key = 0;
      if (in_bounds) key = static_cast<uint32_t>(in[offset] >> 32);
      AddRadixBin(hist, (key >> 24) & 0xffu, in_bounds);
    }
  }
  __syncthreads();
  SelectRadixBin256(hist, warp_totals, &s_remaining, &s_prefix, &s_mask,
                    &s_equal, &s_count, 24);

  for (int shift = 16; shift >= 0; shift -= 8) {
    if (s_equal == s_remaining) break;
    if (tid < kRadixBins) hist[tid] = 0;
    __syncthreads();
    const uint32_t prefix = s_prefix;
    const uint32_t mask = s_mask;
    if constexpr (kRegIters > 0) {
      StaticFor<kRegIters>([&](auto idx) {
        constexpr int iter = decltype(idx)::value;
        const size_t offset = static_cast<size_t>(iter) * kBlockThreads + tid;
        const bool in_bounds = offset < total;
        const uint32_t key = reg_keys[iter];
        AddRadixBin(hist, (key >> shift) & 0xffu,
                    in_bounds && ((key & mask) == prefix));
      });
    } else {
      for (size_t iter = 0; iter < full_iters; ++iter) {
        const size_t offset = iter * kBlockThreads + tid;
        const bool in_bounds = offset < total;
        uint32_t key = 0;
        if (in_bounds) key = static_cast<uint32_t>(in[offset] >> 32);
        AddRadixBin(hist, (key >> shift) & 0xffu,
                    in_bounds && ((key & mask) == prefix));
      }
    }
    __syncthreads();
    SelectRadixBin256(hist, warp_totals, &s_remaining, &s_prefix, &s_mask,
                      &s_equal, &s_count, shift);
  }

  const uint32_t threshold = s_prefix;
  const uint32_t needed_equal = s_remaining;
  const uint32_t n_above = static_cast<uint32_t>(k) - needed_equal;
  const bool take_all_equal = (s_equal == needed_equal);

  auto compact_smem = [&](bool take, uint32_t key, uint32_t inv_idx,
                          uint32_t base_offset) {
    const unsigned mask_take = __ballot_sync(0xffffffffu, take);
    if (mask_take != 0u) {
      uint32_t warp_base = 0;
      if (lane == 0) {
        warp_base =
            atomicAdd(&s_count, static_cast<uint32_t>(__popc(mask_take)));
      }
      warp_base = __shfl_sync(0xffffffffu, warp_base, 0);
      if (take) {
        const uint32_t slot =
            base_offset + warp_base +
            static_cast<uint32_t>(__popc(mask_take & ((1u << lane) - 1u)));
        if (slot < static_cast<uint32_t>(kBlockThreads)) {
          cand_keys[slot] = key;
          cand_idx[slot] = static_cast<int32_t>(~inv_idx);
        }
      }
    }
  };

  if constexpr (kRegIters > 0) {
    StaticFor<kRegIters>([&](auto idx) {
      constexpr int iter = decltype(idx)::value;
      const size_t offset = static_cast<size_t>(iter) * kBlockThreads + tid;
      const bool in_bounds = offset < total;
      const uint32_t key = reg_keys[iter];
      const bool take =
          in_bounds && (take_all_equal ? (key >= threshold) : (key > threshold));
      compact_smem(take, key, reg_inv_idx[iter], 0);
    });
  } else {
    for (size_t iter = 0; iter < full_iters; ++iter) {
      const size_t offset = iter * kBlockThreads + tid;
      const bool in_bounds = offset < total;
      uint32_t key = 0;
      uint32_t inv_idx = 0;
      if (in_bounds) {
        const uint64_t comp = in[offset];
        key = static_cast<uint32_t>(comp >> 32);
        inv_idx = static_cast<uint32_t>(comp & 0xffffffffu);
      }
      const bool take =
          in_bounds && (take_all_equal ? (key >= threshold) : (key > threshold));
      compact_smem(take, key, inv_idx, 0);
    }
  }
  __syncthreads();
  bool consistent =
      (s_count == (take_all_equal ? static_cast<uint32_t>(k) : n_above));

  // Ties at threshold: radix-select the `needed_equal` largest `~index` values
  // (smallest indices) among candidates with `key == threshold`. Indices are
  // unique across the row, so selection always terminates with an exact cut.
  if (!take_all_equal) {
    // Wait for all threads to finish reading `s_count` above before thread 0
    // resets shared radix state for the tie-breaking passes.
    __syncthreads();
    if (tid == 0) {
      s_prefix = 0;
      s_mask = 0;
      s_remaining = needed_equal;
      s_equal = 0;
      s_count = 0;
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
      if (shift < 24 && s_equal == s_remaining) break;
      if (tid < kRadixBins) hist[tid] = 0;
      __syncthreads();
      const uint32_t prefix = s_prefix;
      const uint32_t mask = s_mask;
      if constexpr (kRegIters > 0) {
        StaticFor<kRegIters>([&](auto idx) {
          constexpr int iter = decltype(idx)::value;
          const size_t offset =
              static_cast<size_t>(iter) * kBlockThreads + tid;
          const bool in_bounds = offset < total;
          const uint32_t key = reg_keys[iter];
          const uint32_t inv_idx = reg_inv_idx[iter];
          AddRadixBin(
              hist, (inv_idx >> shift) & 0xffu,
              in_bounds && key == threshold && ((inv_idx & mask) == prefix));
        });
      } else {
        for (size_t iter = 0; iter < full_iters; ++iter) {
          const size_t offset = iter * kBlockThreads + tid;
          const bool in_bounds = offset < total;
          uint32_t key = 0;
          uint32_t inv_idx = 0;
          if (in_bounds) {
            const uint64_t comp = in[offset];
            key = static_cast<uint32_t>(comp >> 32);
            inv_idx = static_cast<uint32_t>(comp & 0xffffffffu);
          }
          AddRadixBin(
              hist, (inv_idx >> shift) & 0xffu,
              in_bounds && key == threshold && ((inv_idx & mask) == prefix));
        }
      }
      __syncthreads();
      SelectRadixBin256(hist, warp_totals, &s_remaining, &s_prefix, &s_mask,
                        &s_equal, &s_count, shift);
    }

    const uint32_t idx_threshold = s_prefix;
    consistent = consistent && (s_equal == s_remaining);

    if constexpr (kRegIters > 0) {
      StaticFor<kRegIters>([&](auto idx) {
        constexpr int iter = decltype(idx)::value;
        const size_t offset = static_cast<size_t>(iter) * kBlockThreads + tid;
        const bool in_bounds = offset < total;
        const uint32_t key = reg_keys[iter];
        const uint32_t inv_idx = reg_inv_idx[iter];
        const bool take =
            in_bounds && key == threshold && inv_idx >= idx_threshold;
        compact_smem(take, threshold, inv_idx, n_above);
      });
    } else {
      for (size_t iter = 0; iter < full_iters; ++iter) {
        const size_t offset = iter * kBlockThreads + tid;
        const bool in_bounds = offset < total;
        uint32_t key = 0;
        uint32_t inv_idx = 0;
        if (in_bounds) {
          const uint64_t comp = in[offset];
          key = static_cast<uint32_t>(comp >> 32);
          inv_idx = static_cast<uint32_t>(comp & 0xffffffffu);
        }
        const bool take =
            in_bounds && key == threshold && inv_idx >= idx_threshold;
        compact_smem(take, threshold, inv_idx, n_above);
      }
    }
    __syncthreads();
    consistent = consistent && (s_count == needed_equal);
  }

  // Bitonic sort of the k candidates, padded to a power of two.
  int n = 1;
  while (n < k) n <<= 1;
  if (tid >= k && tid < n) {
    cand_keys[tid] = 0;
    cand_idx[tid] = INT32_MAX;
  }
  __syncthreads();
  for (int size = 2; size <= n; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const int partner = tid ^ stride;
      if (tid < n && partner > tid) {
        const uint32_t ka = cand_keys[tid], kb = cand_keys[partner];
        const int32_t ia = cand_idx[tid], ib = cand_idx[partner];
        const bool a_first = ka > kb || (ka == kb && ia < ib);
        const bool b_first = kb > ka || (kb == ka && ib < ia);
        const bool swap = ((tid & size) == 0) ? b_first : a_first;
        if (swap) {
          cand_keys[tid] = kb;
          cand_keys[partner] = ka;
          cand_idx[tid] = ib;
          cand_idx[partner] = ia;
        }
      }
      __syncthreads();
    }
  }

  if (tid < k) {
    const size_t out = row_idx * static_cast<size_t>(k) + tid;
    ids[out] = cand_idx[tid];
    values[out] = KeyFloat(cand_keys[tid]);
  }
  if (tid == 0) {
    flags[row_idx] =
        s_tile_flags | (consistent ? 0 : kLiteRtNvidiaTopKCandidatesInconsistent);
  }
}

template <typename T>
cudaError_t LaunchTiled(const T* logits, size_t rows, size_t count, int k,
                        int32_t* ids, float* values, int32_t* flags,
                        void* workspace, size_t workspace_bytes,
                        cudaStream_t stream) {
  const size_t required =
      LiteRtNvidiaTopKCandidatesTiledWorkspaceBytes(rows, count, k);
  if (logits == nullptr || ids == nullptr || values == nullptr ||
      flags == nullptr || workspace == nullptr || required == 0 ||
      workspace_bytes < required) {
    return cudaErrorInvalidValue;
  }
  const int tiles = TiledTileCount(count, k);
  if (tiles <= 1 || rows > 65535) {
    return Launch(logits, rows, count, k, ids, values, flags, stream);
  }
  const size_t cand_bytes = AlignUp(rows * static_cast<size_t>(tiles) *
                                        static_cast<size_t>(k) *
                                        sizeof(uint64_t),
                                    kWorkspaceAlign);
  auto* base = static_cast<uint8_t*>(workspace);
  auto* candidates = reinterpret_cast<uint64_t*>(base);
  auto* tile_flags = reinterpret_cast<int32_t*>(base + cand_bytes);

  const dim3 stage1_grid(static_cast<unsigned>(tiles),
                         static_cast<unsigned>(rows));
  const size_t max_chunk = (count + static_cast<size_t>(tiles) - 1) /
                           static_cast<size_t>(tiles);
  if (max_chunk <= static_cast<size_t>(16 * kStage1Threads)) {
    TopKCandidatesTiledStage1Kernel<T, 16>
        <<<stage1_grid, kStage1Threads, 0, stream>>>(logits, count, k, tiles,
                                                     candidates, tile_flags);
  } else {
    TopKCandidatesTiledStage1Kernel<T, 0>
        <<<stage1_grid, kStage1Threads, 0, stream>>>(logits, count, k, tiles,
                                                     candidates, tile_flags);
  }
  cudaError_t status = cudaPeekAtLastError();
  if (status != cudaSuccess) return status;

  const size_t stage2_total =
      static_cast<size_t>(tiles) * static_cast<size_t>(k);
  if (k <= kStage2SmallThreads) {
    if (stage2_total <= static_cast<size_t>(16 * kStage2SmallThreads)) {
      TopKCandidatesTiledStage2Kernel<kStage2SmallThreads, 16>
          <<<static_cast<unsigned>(rows), kStage2SmallThreads, 0, stream>>>(
              candidates, tile_flags, tiles, k, ids, values, flags);
    } else {
      TopKCandidatesTiledStage2Kernel<kStage2SmallThreads, 0>
          <<<static_cast<unsigned>(rows), kStage2SmallThreads, 0, stream>>>(
              candidates, tile_flags, tiles, k, ids, values, flags);
    }
  } else {
    TopKCandidatesTiledStage2Kernel<kStage2LargeThreads, 0>
        <<<static_cast<unsigned>(rows), kStage2LargeThreads, 0, stream>>>(
            candidates, tile_flags, tiles, k, ids, values, flags);
  }
  return cudaPeekAtLastError();
}

}  // namespace

extern "C" int LiteRtNvidiaTopKCandidatesMaxK(void) { return kMaxK; }

extern "C" cudaError_t LiteRtNvidiaLaunchF32TopKCandidateRows(
    const float* logits, size_t rows, size_t count, int k, int32_t* ids,
    float* values, int32_t* flags, cudaStream_t stream) {
  return Launch(logits, rows, count, k, ids, values, flags, stream);
}

extern "C" cudaError_t LiteRtNvidiaLaunchF16TopKCandidateRows(
    const uint16_t* logits, size_t rows, size_t count, int k, int32_t* ids,
    float* values, int32_t* flags, cudaStream_t stream) {
  return Launch(reinterpret_cast<const __half*>(logits), rows, count, k, ids,
                values, flags, stream);
}

extern "C" size_t LiteRtNvidiaTopKCandidatesTiledWorkspaceBytes(size_t rows,
                                                                size_t count,
                                                                int k) {
  if (!ValidTopKArgs(rows, count, k)) {
    return 0;
  }
  const int tiles = TiledTileCount(count, k);
  if (tiles <= 1 || rows > 65535) {
    return kWorkspaceAlign;
  }
  const size_t per_row_tiles = static_cast<size_t>(tiles);
  if (rows > std::numeric_limits<size_t>::max() / per_row_tiles) return 0;
  const size_t total_tiles = rows * per_row_tiles;
  const size_t per_tile_cand_bytes = static_cast<size_t>(k) * sizeof(uint64_t);
  if (total_tiles >
      (std::numeric_limits<size_t>::max() - kWorkspaceAlign) /
          per_tile_cand_bytes) {
    return 0;
  }
  const size_t cand_bytes =
      AlignUp(total_tiles * per_tile_cand_bytes, kWorkspaceAlign);
  const size_t flags_bytes =
      AlignUp(total_tiles * sizeof(int32_t), kWorkspaceAlign);
  if (cand_bytes > std::numeric_limits<size_t>::max() - flags_bytes) return 0;
  return cand_bytes + flags_bytes;
}

extern "C" cudaError_t LiteRtNvidiaLaunchF32TopKCandidateRowsTiled(
    const float* logits, size_t rows, size_t count, int k, int32_t* ids,
    float* values, int32_t* flags, void* workspace, size_t workspace_bytes,
    cudaStream_t stream) {
  return LaunchTiled(logits, rows, count, k, ids, values, flags, workspace,
                     workspace_bytes, stream);
}

extern "C" cudaError_t LiteRtNvidiaLaunchF16TopKCandidateRowsTiled(
    const uint16_t* logits, size_t rows, size_t count, int k, int32_t* ids,
    float* values, int32_t* flags, void* workspace, size_t workspace_bytes,
    cudaStream_t stream) {
  return LaunchTiled(reinterpret_cast<const __half*>(logits), rows, count, k,
                     ids, values, flags, workspace, workspace_bytes, stream);
}
