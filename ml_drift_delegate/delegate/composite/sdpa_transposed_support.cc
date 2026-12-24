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

#include "ml_drift_delegate/delegate/composite/sdpa_transposed_support.h"

#include <algorithm>
#include <cstdint>

#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift

namespace litert::ml_drift {

FlashDecodeTuning GetFlashDecodeTuning(const ::ml_drift::GpuInfo& gpu_info) {
  FlashDecodeTuning tuning;
  tuning.target_work_groups =
      std::max(tuning.target_work_groups, 2 * gpu_info.GetComputeUnitsCount());
  const int max_work_group_size = gpu_info.GetMaxWorkGroupTotalSize();
  if (max_work_group_size > 0) {
    // Keep both kernels within the work-group size limit of the device.
    while (tuning.threads > tuning.reduce_threads &&
           tuning.threads > max_work_group_size) {
      tuning.threads /= 2;
    }
    while (tuning.num_simd_groups > 1 &&
           tuning.num_simd_groups * 32 > max_work_group_size) {
      tuning.num_simd_groups /= 2;
    }
  }
  if (gpu_info.IsAdreno() && gpu_info.IsApiOpenCl()) {
    // The Adreno OpenCL compiler limits the work-group size of a kernel by its
    // register use, regardless of `reqd_work_group_size`. The work-group
    // kernel keeps the scores, running maximum, normalizer and output
    // accumulator of every query head of the work group in registers, and
    // with 4 heads per work group (e.g. GQA group 4 with head dim 256 or 512)
    // Adreno 830 limits the kernel to 192 work items, so the 256-work-item
    // dispatch fails with CL_INVALID_WORK_GROUP_SIZE. With 2 heads per work
    // group the limit is 384 work items and decode is as fast (b/578633071).
    tuning.max_heads_per_work_group = 2;
    // The scores of every key a work item handles per chunk are in registers
    // too: with 2 heads per work group and 4 keys per work item (a split of
    // more than 768 keys, e.g. an 8K cache in 10 splits) Adreno 830 limits the
    // kernel to 192 work items, so tuning finds no work-group size for the
    // 256-work-item kernel. With at most 2 keys per work item a split takes
    // more chunks instead.
    tuning.max_keys_per_thread = 2;
    const auto& adreno = gpu_info.adreno_info;
    // `AdrenoInfo` defaults to `compute_units = 1` when `adreno_gpu` is
    // `kUnknown`, so require a recognized GPU before treating it as low-end.
    if (adreno.adreno_gpu != ::ml_drift::AdrenoGpu::kUnknown &&
        (adreno.IsLowEnd() || adreno.IsAdreno3xx() || adreno.IsAdreno4xx() ||
         adreno.IsAdreno5xx())) {
      // Low-end (1-CU, e.g. Adreno 610/612/702 with half the register file of
      // standard Adreno 6xx) and older Adreno GPUs compile the 2-head,
      // 2-key/thread Flash-Decode kernel with a CL_KERNEL_WORK_GROUP_SIZE below
      // 256 (160 on Adreno 610 for Qwen3-0.6B, b/578633071). Use a 128-thread
      // work group with 1 query head and 1 key per work item per chunk so the
      // kernel stays within the per-kernel limit while still supporting head
      // dims up to 512 (128 slices).
      tuning.threads = std::min(tuning.threads, 128);
      tuning.max_heads_per_work_group = 1;
      tuning.max_keys_per_thread = 1;
    }
  }
  if (gpu_info.IsApiWebGpu() &&
      gpu_info.webgpu_info.max_compute_workgroup_storage_size > 0) {
    // WebGPU validates the workgroup storage of a pipeline against the limit
    // of the device: 16 KB by default, or the adapter limit when requested.
    tuning.local_memory_bytes =
        gpu_info.webgpu_info.max_compute_workgroup_storage_size;
  }
  if (SupportsWave32Vec4SimdReduce(gpu_info) && tuning.threads % 32 == 0) {
    // The SIMD-group variant of the work-group kernel needs less local memory,
    // so more work groups fit on a GPU core. Those with 4 query heads read
    // each K/V head twice for a GQA group of 8, but the second read mostly
    // hits the GPU cache: on M4 Pro, Gemma 4 26B-A4B global attention takes
    // 686 us per layer at a 31.8K context with 4 heads and 671 us with 8,
    // while at 1K 4 heads take 53 us and 8 heads 83 us.
    tuning.simd_work_group = true;
    tuning.max_heads_per_work_group = 4;
  }
  // TODO(b/553029558): Use the local memory size of OpenCL
  // (`CL_DEVICE_LOCAL_MEM_SIZE`), Metal (`maxThreadgroupMemoryLength`) and
  // Vulkan (`maxComputeSharedMemorySize`) devices once `GpuInfo` reports it.
  return tuning;
}

int MaxFlashDecodeKeysPerThread(const FlashDecodeTuning& tuning, int heads) {
  return std::clamp(2048 / (heads * tuning.threads), 1,
                    std::max(1, tuning.max_keys_per_thread));
}

int FlashDecodeLocalMemoryBytes(const FlashDecodeTuning& tuning, int heads,
                                int slices) {
  constexpr int kFloatBytes = static_cast<int>(sizeof(float));
  const int threads = tuning.threads;
  if (tuning.simd_work_group) {
    const int q_local = heads * slices * 4 * kFloatBytes;
    const int p_local = heads * threads * kFloatBytes;
    const int red_local = 2 * heads * (threads / 32) * kFloatBytes;
    // The output accumulators reuse `p_local` when it holds a float4 for every
    // work item (`SimdWorkGroupAccumulatorsReuseScores`).
    const int acc_local = SimdWorkGroupAccumulatorsReuseScores(heads)
                              ? 0
                              : threads * 4 * kFloatBytes;
    return q_local + p_local + red_local + acc_local;
  }
  const int chunk = threads * MaxFlashDecodeKeysPerThread(tuning, heads);
  const int q_local = heads * slices * 4 * kFloatBytes;
  const int p_local = heads * chunk * kFloatBytes;
  const int red_local = heads * threads * kFloatBytes;
  const int red2_local = heads * tuning.reduce_threads * kFloatBytes;
  const int acc_local = threads * 4 * kFloatBytes;
  return q_local + p_local + red_local + red2_local + acc_local;
}

bool SimdWorkGroupAccumulatorsReuseScores(int heads) { return heads >= 4; }

bool SupportsWave32Vec4SimdReduce(const ::ml_drift::GpuInfo& gpu_info) {
  return gpu_info.IsWaveSizeEqualTo32() && gpu_info.IsApiMetal();
}

bool SupportsWaveMatrixPrefill(const ::ml_drift::GpuInfo& gpu_info) {
  return gpu_info.IsApple() && gpu_info.IsApiMetal();
}

bool SupportsMetal4MppFlashPrefill(const ::ml_drift::GpuInfo& gpu_info,
                                   const ::ml_drift::BHWC& q_shape) {
  return gpu_info.SupportsAppleWaveMatrix16x16x16() &&
         !gpu_info.metal_info.has_bugs_with_mpp &&
         (q_shape.c == 64 || q_shape.c == 128);
}

bool SupportsFusedSdpaKernels(const ::ml_drift::GpuInfo& gpu_info) {
  return (gpu_info.IsApple() && gpu_info.IsApiMetal()) ||
         gpu_info.IsApiOpenCl() || gpu_info.IsApiWebGpu();
}

FlashDecodeConfig GetFlashDecodeConfig(const ::ml_drift::GpuInfo& gpu_info,
                                       const ::ml_drift::BHWC& q_shape,
                                       const ::ml_drift::BHWC& k_shape) {
  FlashDecodeConfig config;
  config.tuning = GetFlashDecodeTuning(gpu_info);
  if (k_shape.h <= 0 || q_shape.h < k_shape.h || q_shape.h % k_shape.h != 0) {
    return config;
  }
  const int group_size = q_shape.h / k_shape.h;
  const int slices = q_shape.c / 4;
  constexpr uint64_t kHalfBytes = 2;
  const uint64_t kv_cache_bytes = 2 * static_cast<uint64_t>(k_shape.b) *
                                  k_shape.h * k_shape.w * q_shape.c *
                                  kHalfBytes;
  if (config.tuning.simd_work_group) {
    if (kv_cache_bytes >= kSimdWorkGroupFullGqaKvBytes) {
      // Once the layer's K/V caches outgrow the GPU cache, process the whole
      // 8-head GQA group in one work group (25,088 B <= 32 KB for head dim 512)
      // with one lane per key so K/V is read from DRAM once in coalesced cache
      // lines and `q_local` is broadcast uniformly across every SIMD group.
      config.tuning.max_heads_per_work_group =
          std::max(config.tuning.max_heads_per_work_group, 8);
      config.tuning.lanes_per_key = 1;
    }
    // Split the dot product of a key across as many lanes as divide its
    // channel slices, e.g. a single lane for head dim 4.
    while (config.tuning.lanes_per_key > 1 &&
           slices % config.tuning.lanes_per_key != 0) {
      config.tuning.lanes_per_key /= 2;
    }
  }
  const bool work_group_supports_slices = slices > 0 &&
                                          slices <= config.tuning.threads &&
                                          config.tuning.threads % slices == 0;
  // Use the register-resident wave-SIMD kernel for 64 <= head_dim <= 256 (at
  // most 2 float4 slices per lane) and for non-power-of-two head_dim <= 512
  // whose slices do not divide the work-group size. Power-of-two head_dim 512
  // keeps the 4-head SIMD work-group kernel, which shares K/V reads across 4
  // GQA query heads via local memory.
  if (SupportsWave32Vec4SimdReduce(gpu_info) && q_shape.c >= 64 &&
      q_shape.c <= 512 && q_shape.c % 4 == 0 &&
      config.tuning.num_simd_groups > 1 &&
      (q_shape.c <= 256 || !work_group_supports_slices)) {
    config.use_wave_simd = true;
    // When the query heads alone fill the GPU (e.g. Qwen3 with 16 or 32 query
    // heads on a 20-core Apple GPU), grouping GQA heads and splitting the keys
    // leave fewer, smaller work groups and add a combine dispatch per layer,
    // which costs more than the shared K/V reads save (Qwen3-0.6B decode: -2.4%
    // on M4 Pro). Keep one query head per work group, a single split and all
    // `num_simd_groups` waves then, except for large GQA groups with long
    // caches: with at least `kWaveSimdGqaSplitMinGroupSize` query heads per K/V
    // head and `kWaveSimdGqaSplitKvBytes` of K/V, the per-head work groups
    // re-read the K/V shared by their GQA group from DRAM that many times.
    // Smaller GQA groups regressed (Qwen3-0.6B, GQA group 2) or are unmeasured
    // with long caches, so they keep one query head per work group.
    const int compute_units = std::max(1, gpu_info.GetComputeUnitsCount());
    const bool query_heads_fill_gpu =
        q_shape.h * q_shape.w * 2 >= compute_units;
    const bool split_long_gqa_cache =
        group_size >= kWaveSimdGqaSplitMinGroupSize &&
        kv_cache_bytes >= kWaveSimdGqaSplitKvBytes;
    if (query_heads_fill_gpu && !split_long_gqa_cache) {
      return config;
    }
    // Share each K/V load across GQA sibling query heads while keeping per-lane
    // `q` and `out_acc` accumulators within 4 `float4`s (16 floats each) so
    // the kernel avoids register spilling on Apple GPUs.
    const int slices_per_lane = (slices + 31) / 32;
    const int max_wave_heads = std::clamp(4 / slices_per_lane, 1, 4);
    for (int h = std::min(group_size, max_wave_heads); h >= 1; --h) {
      if (group_size % h == 0) {
        config.heads = h;
        break;
      }
    }
    // Partition the K/V sequence of each head group across splits, keeping at
    // least 256 keys per split to amortize the combine dispatch:
    // - When the head groups do not fill the GPU (e.g. 4 head groups on a
    //   20-core Apple GPU), use enough splits for about one work group per
    //   compute unit (at most 16).
    // - For large GQA groups with long caches, whose query heads fill the GPU,
    //   use enough splits for about `kLongCacheWorkGroupsPerComputeUnit` work
    //   groups per compute unit (at most 32), which keeps enough K/V loads in
    //   flight to saturate DRAM bandwidth (Muse-Glimmer 1.5 30B, 32 query heads
    //   per 2 K/V heads, on a 40-core M5 Max: 27.6 vs. 22.0 tok/s at 128K with
    //   20 splits).
    const int work_groups = (q_shape.h / config.heads) * q_shape.w;
    constexpr int kMinWaveSplitKeys = 256;
    if (query_heads_fill_gpu) {
      constexpr int kLongCacheWorkGroupsPerComputeUnit = 4;
      constexpr int kMaxLongCacheSplits = 32;
      const int wanted_work_groups =
          kLongCacheWorkGroupsPerComputeUnit * compute_units;
      const int wanted_splits =
          (wanted_work_groups + work_groups - 1) / work_groups;
      const int max_splits =
          std::clamp(k_shape.w / kMinWaveSplitKeys, 1, kMaxLongCacheSplits);
      config.splits = std::clamp(wanted_splits, 1, max_splits);
    } else {
      const int wanted_splits =
          std::min(16, (compute_units + work_groups - 1) / work_groups);
      const int max_splits = std::max(1, k_shape.w / kMinWaveSplitKeys);
      config.splits = std::clamp(wanted_splits, 1, max_splits);
    }
    if (config.heads > 1 || config.splits > 1) {
      config.tuning.num_simd_groups =
          std::min(config.tuning.num_simd_groups, 8);
    }
    return config;
  }
  // Process as many query heads of the GQA group per work group as divide the
  // group and keep the kernel within the local memory budget of the device.
  // With head dim 512 (128 slices), the portable kernel needs 37,888 B for 8
  // heads but only 25,088 B for 4. If not even one head fits, `heads` stays 1
  // and `IsSupportedFlashSdpaShape` rejects the config, so the op falls back to
  // the decomposed graph.
  for (int h = std::min(group_size, config.tuning.max_heads_per_work_group);
       h >= 1; --h) {
    if (group_size % h == 0 &&
        FlashDecodeLocalMemoryBytes(config.tuning, h, slices) <=
            config.tuning.local_memory_bytes) {
      config.heads = h;
      break;
    }
  }
  const int work_groups = (q_shape.h / config.heads) * q_shape.w;
  const int wanted_splits =
      (config.tuning.target_work_groups + work_groups - 1) / work_groups;
  const int max_splits = std::max(1, k_shape.w / config.tuning.min_split_keys);
  config.splits = std::clamp(wanted_splits, 1, max_splits);
  return config;
}

namespace {

// Shape conditions shared by the fused kernels: whole channel slices (a
// positive head dim that is a multiple of 4), query heads that are a multiple
// of the K/V heads (query head `h` reads K/V head `h / (q_heads / kv_heads)`),
// and a packed cache layout of whole blocks of 4 keys.
bool IsSupportedFusedSdpaShape(const ::ml_drift::BHWC& q_shape,
                               const ::ml_drift::BHWC& k_shape) {
  return q_shape.c > 0 && q_shape.c % 4 == 0 && k_shape.h > 0 &&
         q_shape.h >= k_shape.h && q_shape.h % k_shape.h == 0 &&
         k_shape.w % 4 == 0;
}

}  // namespace

bool IsSupportedFlashSdpaShape(const ::ml_drift::GpuInfo& gpu_info,
                               const ::ml_drift::BHWC& q_shape,
                               const ::ml_drift::BHWC& k_shape) {
  if (!IsSupportedFusedSdpaShape(q_shape, k_shape)) {
    return false;
  }
  const FlashDecodeConfig config =
      GetFlashDecodeConfig(gpu_info, q_shape, k_shape);
  if (config.use_wave_simd) {
    return true;
  }
  const int slices = q_shape.c / 4;
  const int threads = config.tuning.threads;
  return slices <= threads && threads % slices == 0 &&
         FlashDecodeLocalMemoryBytes(config.tuning, config.heads, slices) <=
             config.tuning.local_memory_bytes;
}

bool IsSupportedFlashPrefillShape(const ::ml_drift::BHWC& q_shape,
                                  const ::ml_drift::BHWC& k_shape) {
  // The MMA prefill kernel covers at most 32 channel slices.
  return IsSupportedFusedSdpaShape(q_shape, k_shape) && q_shape.c <= 128;
}

bool PrefersChunkedDecomposedPrefill(const ::ml_drift::GpuInfo& gpu_info) {
  return gpu_info.IsApiWebGpu() && gpu_info.IsApple();
}

uint64_t DecomposedSdpaScoreBytes(const ::ml_drift::BHWC& q_shape,
                                  const ::ml_drift::BHWC& k_shape) {
  constexpr uint64_t kHalfBytes = 2;
  return static_cast<uint64_t>(q_shape.b) * q_shape.h * q_shape.w * k_shape.w *
         kHalfBytes;
}

namespace {

// `bytes`, at most the maximum buffer allocation of an OpenCL device.
uint64_t ClampToMaxAllocation(const ::ml_drift::GpuInfo& gpu_info,
                              uint64_t bytes) {
  if (gpu_info.IsApiOpenCl() && gpu_info.opencl_info.max_allocation_size > 0) {
    return std::min(bytes, gpu_info.opencl_info.max_allocation_size);
  }
  return bytes;
}

}  // namespace

uint64_t DecomposedSdpaScoreChunkBudget(const ::ml_drift::GpuInfo& gpu_info,
                                        uint64_t max_score_bytes,
                                        uint64_t max_chunk_bytes) {
  const bool keeps_prefill_budget_on_one_gemm =
      SupportsFusedSdpaKernels(gpu_info) &&
      !SupportsWaveMatrixPrefill(gpu_info) &&
      !PrefersChunkedDecomposedPrefill(gpu_info);
  const uint64_t budget = keeps_prefill_budget_on_one_gemm
                              ? std::max(max_chunk_bytes, max_score_bytes)
                              : max_chunk_bytes;
  // Each chunk must also fit one buffer of an OpenCL device, even when its
  // maximum allocation is below `max_chunk_bytes`.
  return ClampToMaxAllocation(gpu_info, budget);
}

int DecomposedSdpaBytesPerScore(::ml_drift::DataType data_type,
                                bool from_cache_update) {
  const int bytes = ::ml_drift::SizeOf(data_type);
  return from_cache_update ? bytes : 2 * bytes;
}

int NumDecomposedSdpaScoreChunks(const ::ml_drift::BHWC& q_shape,
                                 const ::ml_drift::BHWC& k_shape,
                                 uint64_t max_chunk_bytes,
                                 int bytes_per_score) {
  if (k_shape.h <= 0 || q_shape.h < k_shape.h || q_shape.h % k_shape.h != 0) {
    return 1;
  }
  const int gqa_ratio = q_shape.h / k_shape.h;
  const uint64_t score_bytes = static_cast<uint64_t>(q_shape.b) * q_shape.h *
                               q_shape.w * k_shape.w * bytes_per_score;
  for (int chunks = 1; chunks < gqa_ratio; ++chunks) {
    // The score bytes are a multiple of `gqa_ratio`, so the division is exact.
    if (gqa_ratio % chunks == 0 && score_bytes / chunks <= max_chunk_bytes) {
      return chunks;
    }
  }
  return gqa_ratio;
}

bool UsesWorkGroupFlashPrefill(const ::ml_drift::GpuInfo& gpu_info,
                               const ::ml_drift::BHWC& q_shape,
                               const ::ml_drift::BHWC& k_shape,
                               uint64_t max_score_bytes) {
  if (SupportsWaveMatrixPrefill(gpu_info) || q_shape.w <= 1) {
    return false;
  }
  uint64_t score_bytes = DecomposedSdpaScoreBytes(q_shape, k_shape);
  if (PrefersChunkedDecomposedPrefill(gpu_info)) {
    // The decomposed graph only keeps one score chunk live. The score bytes
    // are a multiple of the number of chunks, so the division is exact.
    score_bytes /= NumDecomposedSdpaScoreChunks(
        q_shape, k_shape, kMaxDecomposedSdpaScoreChunkBytes);
  }
  return score_bytes > ClampToMaxAllocation(gpu_info, max_score_bytes);
}

bool UsesFlashDecodeForShape(const ::ml_drift::GpuInfo& gpu_info,
                             const ::ml_drift::BHWC& q_shape,
                             const ::ml_drift::BHWC& k_shape) {
  if (!gpu_info.IsApiWebGpu()) {
    return true;
  }
  if (k_shape.h <= 0 || q_shape.h % k_shape.h != 0) {
    return false;
  }
  const FlashDecodeConfig config =
      GetFlashDecodeConfig(gpu_info, q_shape, k_shape);
  return config.use_wave_simd || config.heads == q_shape.h / k_shape.h;
}

bool UsesFusedSdpaKernel(const ::ml_drift::GpuInfo& gpu_info,
                         const ::ml_drift::BHWC& q_shape,
                         const ::ml_drift::BHWC& k_shape, bool is_prefill,
                         bool from_cache_update) {
  if (!from_cache_update || !SupportsFusedSdpaKernels(gpu_info)) {
    return false;
  }
  if (is_prefill && SupportsWaveMatrixPrefill(gpu_info)) {
    return IsSupportedFlashPrefillShape(q_shape, k_shape);
  }
  if (is_prefill && q_shape.w > 1) {
    if (!UsesWorkGroupFlashPrefill(gpu_info, q_shape, k_shape)) {
      return false;
    }
  } else if (q_shape.w != 1) {
    // Multi-token decode (e.g. a speculative-decoding verifier) keeps its mask.
    return false;
  } else if (!UsesFlashDecodeForShape(gpu_info, q_shape, k_shape)) {
    return false;
  }
  return IsSupportedFlashSdpaShape(gpu_info, q_shape, k_shape);
}

}  // namespace litert::ml_drift
