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

// Device and shape support checks of the fused SDPA (Flash-Attention) kernels
// of `odml.sdpa_transposed`. They live in their own library so that the
// parsers, which decide whether the BOOL causal mask can be pruned, and the
// kernel builder, which picks the kernel, share one implementation.

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_SDPA_TRANSPOSED_SUPPORT_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_SDPA_TRANSPOSED_SUPPORT_H_

#include <cstdint>

#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift

namespace litert::ml_drift {

// Launch and split-K parameters of the Flash-Decode kernels. They depend on the
// GPU, so they are chosen per device by `GetFlashDecodeTuning`.
struct FlashDecodeTuning {
  // Number of SIMD groups (waves of 32 lanes) cooperating on one query head in
  // the wave-SIMD kernel. At most 32, so wave 0 can reduce one value per wave.
  int num_simd_groups = 16;
  // Number of work items per work group in the work-group reduction kernel.
  int threads = 256;
  // Work items that combine the per-work-item values in the first stage of a
  // work-group reduction. Every work item then does the second stage itself.
  int reduce_threads = 32;
  // Maximum number of keys scored by each work item per chunk in the portable
  // work-group reduction kernel. The kernel keeps one score per key and query
  // head of the work group in registers, so more keys per work item raise its
  // register use.
  int max_keys_per_thread = 4;
  // Maximum number of query heads sharing one K/V head to process per work
  // group in the work-group reduction kernel so per-head accumulators stay in
  // registers. Larger GQA groups are partitioned across multiple work groups.
  int max_heads_per_work_group = 8;
  // The keys of every query token and K/V head group are split across work
  // groups until there are at least `target_work_groups` work groups, but
  // every split keeps at least `min_split_keys` keys. `GetFlashDecodeTuning`
  // scales this up to at least two work groups per GPU compute unit.
  int target_work_groups = 40;
  int min_split_keys = 256;
  // Local memory budget in bytes of the work-group reduction kernel. Apple GPUs
  // reject compute pipelines that use more than 32 KB of threadgroup memory,
  // and most OpenCL devices report at least 32 KB of local memory. WebGPU
  // devices report their limit (see `GetFlashDecodeTuning`).
  int local_memory_bytes = 32 * 1024;
  // Whether the work-group kernel uses its SIMD-group variant
  // (`GenerateSimdWorkGroupFlashDecodeCode`), for GPUs with fixed 32-lane SIMD
  // groups: the dot product of each key is split across `lanes_per_key`
  // adjacent lanes and combined with shuffles, the chunk maxima and softmax
  // sums use SIMD-group reductions, the query slices stay in float4 so F32
  // queries exceeding the F16 range do not overflow, and each chunk holds
  // `threads` keys whose scores go straight to local memory. It needs half the
  // local memory of the portable kernel, so two work groups fit in 32 KB on a
  // GPU core.
  bool simd_work_group = false;
  // Adjacent SIMD lanes that share the dot product of one key in the
  // SIMD-group variant: a power of two that divides 32 and the channel slices.
  int lanes_per_key = 4;
};

// Returns the Flash-Decode tuning for `gpu_info`.
//
// The defaults were measured on Adreno 830 (work-group reduction kernel): with
// Qwen3 0.6B (8 K/V heads, 1280 cache entries), 5 splits of 256 keys read the
// KV cache at 58 GB/s, compared with 43 GB/s for one work group per K/V head.
// On Adreno (OpenCL) at most 2 query heads share a work group and each work
// item scores at most 2 keys per chunk: with more heads or keys the compiler
// limits the kernel to fewer work items than it is launched with. Low-end
// (1-CU, e.g. Adreno 610) and older Adreno (3xx-5xx) OpenCL GPUs further lower
// this to 128 work items, 1 query head per work group, and 1 key per work item
// per chunk (b/578633071). The wave-SIMD kernel uses 16 waves on Apple GPUs.
//
// On Apple GPUs (Metal) the work-group kernel uses its SIMD-group variant. At
// short contexts it processes at most 4 query heads per work group with 4 SIMD
// lanes per key: measured on M4 Pro with Gemma 4 26B-A4B decode, the global
// attention layers (head dim 512, 8 query heads per K/V head) take 53 us at 1K
// vs. 83 us with 8 heads, because the second K/V read hits the GPU cache. Once
// the K and V caches of a layer reach `kSimdWorkGroupFullGqaKvBytes`, where K/V
// reads come from DRAM, `GetFlashDecodeConfig` processes up to 8 query heads
// per work group with one lane per key so each K/V entry is read from DRAM once
// in coalesced cache lines with uniform `q_local` broadcasts.
// TODO(b/553029558): Tune for Mali, Intel, Nvidia and AMD GPUs.
FlashDecodeTuning GetFlashDecodeTuning(const ::ml_drift::GpuInfo& gpu_info);

// Combined F16 size in bytes of a layer's K and V caches from which the
// SIMD-group work-group Flash-Decode kernel processes up to 8 GQA query heads
// per work group with one SIMD lane per key instead of splitting 8-head GQA
// groups across two 4-head work groups.
inline constexpr uint64_t kSimdWorkGroupFullGqaKvBytes = 32ull << 20;

// Keys scored by each work item per chunk of the portable work-group
// Flash-Decode kernel: at most as many as keep the probabilities of a chunk
// within 8 KB of local memory, and at most `tuning.max_keys_per_thread`.
int MaxFlashDecodeKeysPerThread(const FlashDecodeTuning& tuning, int heads);

// Upper bound of the local memory in bytes used by the work-group Flash-Decode
// kernel for `heads` query heads per work group and `slices` channel slices
// (head_dim / 4).
// - Portable kernel (`GenerateWorkGroupFlashDecodeCode`), assuming the largest
//   chunk of probabilities: the float4 query slices, the probabilities of a
//   chunk, the two reduction stages and the float4 output accumulators.
// - SIMD-group variant (`tuning.simd_work_group`): the float4 query slices, the
//   scores of a chunk of `threads` keys, two per-SIMD-group reduction arrays,
//   and the float4 output accumulators unless they fit in the score buffer.
int FlashDecodeLocalMemoryBytes(const FlashDecodeTuning& tuning, int heads,
                                int slices);

// Whether the SIMD-group variant of the work-group Flash-Decode kernel reduces
// its float4 output accumulators across key groups through the score buffer of
// its `heads` query heads, instead of a separate local array. The buffer holds
// `heads` floats per work item, so it fits a float4 per work item from 4 heads.
bool SimdWorkGroupAccumulatorsReuseScores(int heads);

// Whether the GPU supports fixed 32-lane wave-SIMD vector reductions
// (`ucl::WaveSum` on `half4` / `ucl::WaveMax`).
//
// Limited to Metal: OpenCL `sub_group_reduce_*` has no vector overloads and
// Adreno / Mali waves are not 32 lanes wide; WebGPU and Vulkan need the
// subgroup feature and a fixed subgroup size of 32, which `GpuInfo` does not
// guarantee.
// TODO(b/553029558): Support WebGPU / Vulkan when the device reports a fixed
// 32-lane subgroup size, and OpenCL with per-component reductions.
bool SupportsWave32Vec4SimdReduce(const ::ml_drift::GpuInfo& gpu_info);

// Whether the GPU supports the 8x8 wave-matrix MMA prefill kernel.
// TODO(b/553029558): Support more backends (e.g. Vulkan / WebGPU cooperative
// matrices and OpenCL subgroup matrix extensions).
bool SupportsWaveMatrixPrefill(const ::ml_drift::GpuInfo& gpu_info);

// Whether the GPU and query shape support the Apple10+ Metal 4.0 MPP
// (`mpp::tensor_ops::matmul2d`) Flash-Attention prefill kernel, which processes
// 32 keys per step with register-resident queries and separate K/V
// threadgroup tiles (head_dim 64 or 128).
bool SupportsMetal4MppFlashPrefill(const ::ml_drift::GpuInfo& gpu_info,
                                   const ::ml_drift::BHWC& q_shape);

// Query rows of one query head processed by each SIMD group of the Metal 4 MPP
// Flash-Attention prefill kernel when a threadgroup holds 4 or more heads.
inline constexpr int kMetal4MppFlashPrefillRowsPerSimdGroup = 16;

// Threads of each SIMD group of the Metal 4 MPP Flash-Attention prefill kernel.
inline constexpr int kMetal4MppFlashPrefillThreadsPerSimdGroup = 32;

// Number of GQA sibling query heads (of `gqa_ratio` query heads per K/V head)
// that share one threadgroup, and so each K/V threadgroup tile load, in the
// Metal 4 MPP Flash-Attention prefill kernel for `query_rows` query tokens (the
// static query length of the prefill signature) of `q_heads` query heads.
//
// The kernel picks the largest of 16, 8, 4, 2 and 1 that divides `gqa_ratio`
// (1 if `gqa_ratio <= 0`), with at most 4 heads unless `head_dim` is 128. With
// 4 or more heads each head gets one SIMD group of
// `kMetal4MppFlashPrefillRowsPerSimdGroup` query rows, so 16 heads use 512
// threads. Sharing each K/V tile load across more heads reduces K/V reads,
// which dominate prefill at long contexts.
//
// Heads above 4 are then halved, but not below 4 (the geometry before more
// heads were shared), while
// - the threads exceed `max_threads_per_threadgroup` (0 for no limit), or
// - there would be fewer than 2 threadgroups per compute unit:
//   `ceil(query_rows / 16) * (q_heads / heads) < 2 * compute_units`.
// More heads per threadgroup leave fewer threadgroups, e.g. only 16 for 128
// query rows of 32 query heads with 16 heads per threadgroup, and a short
// prompt at a long context is attention-bound, so that would leave most of a
// large GPU idle. `compute_units` is the approximate number of GPU cores; 0
// disables this occupancy rule.
int Metal4MppFlashPrefillHeadsPerThreadgroup(int gqa_ratio, int head_dim,
                                             int query_rows, int q_heads,
                                             int compute_units,
                                             int max_threads_per_threadgroup);

// Whether fused Flash-Attention kernels can be used on this GPU:
// - Metal on Apple GPUs: the wave-matrix MMA prefill kernel and the wave-SIMD
//   or work-group Flash-Decode kernel.
// - OpenCL and WebGPU: the work-group kernel, for decode and, since it handles
//   one query token per work group, also for prefill whose score tensor (or,
//   with `PrefersChunkedDecomposedPrefill`, score chunk) would be too large
//   (`UsesWorkGroupFlashPrefill`).
// Shape-specific conditions are checked separately (`UsesFusedSdpaKernel`).
bool SupportsFusedSdpaKernels(const ::ml_drift::GpuInfo& gpu_info);

// Largest `[1, heads, tokens, cache_size]` attention score tensor, in bytes,
// that multi-token prefill on backends without the wave-matrix MMA kernel
// (OpenCL, WebGPU) materializes in the decomposed BatchedMatMul + Softmax
// graph. The 2D register-tiled GEMM of that graph has a higher prefill
// throughput than the work-group Flash kernel, which handles one query token
// per work group, but its score tensor grows with the full cache size. Above
// the budget, prefill switches to the work-group Flash kernel, which never
// materializes the scores and only reads the active keys.
//
// 768 MiB keeps an 8K cache of 32 query heads with 1024-token prefill (544 MiB)
// on the GEMM and moves a 32K cache of 16 or more query heads (>= 1 GiB, which
// exceeds the maximum buffer allocation on Adreno) to the Flash kernel.
inline constexpr uint64_t kMaxDecomposedSdpaScoreBytes = 768ull << 20;

// Whether multi-token prefill without the wave-matrix MMA kernel runs the
// decomposed graph on score chunks, as Metal does where the MMA kernel does not
// apply, instead of switching to the work-group Flash kernel above
// `kMaxDecomposedSdpaScoreBytes`: WebGPU on Apple GPUs.
//
// Measured on M5 Max (WebGPU) with Gemma 4 26B-A4B, whose 5 global attention
// layers have 16 query heads sharing 2 K/V heads of head dim 512, warm prefill
// of a full context:
//   32K (31,744 tokens): 965 tok/s on the work-group kernel, 1,300 chunked.
//   64K (63,488 tokens): 568 tok/s on the work-group kernel, 1,038 chunked.
// The chunks keep one chunk-sized score buffer live (128 MiB at 32K and 256 MiB
// at 64K for that model). Score tensors between
// `kMaxDecomposedSdpaScoreChunkBytes` and `kMaxDecomposedSdpaScoreBytes`, which
// other WebGPU devices keep on one GEMM, are split as well.
// TODO(b/553029558): Measure other WebGPU and OpenCL devices.
bool PrefersChunkedDecomposedPrefill(const ::ml_drift::GpuInfo& gpu_info);

// Bytes of the score tensor of the decomposed graph for query `q_shape`
// [b, heads, tokens, head_dim] and K cache `k_shape`
// [b, kv_heads, cache_size, head_dim], assuming F16 storage.
uint64_t DecomposedSdpaScoreBytes(const ::ml_drift::BHWC& q_shape,
                                  const ::ml_drift::BHWC& k_shape);

// Largest score tensor, in bytes, that the decomposed graph materializes at
// once. Above it, the graph runs on chunks of whole query heads of every GQA
// group (`NumDecomposedSdpaScoreChunks`), one after the other, so the memory
// planner reuses one chunk-sized score buffer for all of them.
//
// This bounds long-context prefill where no fused kernel applies, e.g. the
// head-dim-512 global attention layers of Gemma 4 on Metal, which exceed the
// 128 channels of the MMA prefill kernel: with 16 query heads, 2 K/V heads,
// 1024-token prefill and a 32K cache, the score tensor is 1 GiB, and 8 chunks
// of 128 MiB keep 896 MiB of it from being allocated. OpenCL and WebGPU use a
// larger budget (`DecomposedSdpaScoreChunkBudget`).
inline constexpr uint64_t kMaxDecomposedSdpaScoreChunkBytes = 128ull << 20;

// Score bytes per chunk of the decomposed graph on `gpu_info`. OpenCL and
// WebGPU keep prefill whose scores fit `max_score_bytes` on one GEMM, which has
// a higher throughput than the work-group Flash kernel that takes larger float
// prefill (`UsesWorkGroupFlashPrefill`). They only split larger scores, which
// reach the decomposed graph when the Flash kernel does not apply (e.g. INT8 or
// plain K/V tensors), so their budget is the larger of `max_score_bytes` and
// `max_chunk_bytes`. Other backends, and those that prefer chunked prefill
// (`PrefersChunkedDecomposedPrefill`), split above `max_chunk_bytes`. On
// OpenCL, the budget is at most the maximum buffer allocation of the device.
uint64_t DecomposedSdpaScoreChunkBudget(
    const ::ml_drift::GpuInfo& gpu_info,
    uint64_t max_score_bytes = kMaxDecomposedSdpaScoreBytes,
    uint64_t max_chunk_bytes = kMaxDecomposedSdpaScoreChunkBytes);

// Bytes that the decomposed graph keeps live per score element for queries of
// `data_type`: the logits, plus the probabilities that `Softmax` writes next to
// them on plain K/V tensors. With the `odml.cache_update` layout
// (`from_cache_update`), the softmax is folded into the P * V matmul instead.
int DecomposedSdpaBytesPerScore(::ml_drift::DataType data_type,
                                bool from_cache_update);

// Number of chunks that the decomposed graph splits the GQA-folded query rows
// [b, kv_heads, gqa * tokens, head_dim] into so that the score buffers of each
// chunk, at `bytes_per_score` per score element (`DecomposedSdpaBytesPerScore`;
// 2 for F16 logits), fit `max_chunk_bytes`: the smallest divisor of the GQA
// group size `gqa = q_shape.h / k_shape.h` that does, or `gqa` (one query head
// per K/V head and chunk). Chunks hold whole query heads, so a
// `[*, 1, tokens, keys]` mask applies to every chunk as it does to the folded
// rows. Returns 1 for plain multi-head attention and when the whole score
// tensor fits. Chunks do not split the query tokens, so the budget is not met
// when one query head per K/V head still exceeds it, e.g. with multi-head
// attention or long prefill chunks.
int NumDecomposedSdpaScoreChunks(const ::ml_drift::BHWC& q_shape,
                                 const ::ml_drift::BHWC& k_shape,
                                 uint64_t max_chunk_bytes,
                                 int bytes_per_score = 2);

// Whether multi-token prefill (`q_shape.w > 1`) on a backend without the
// wave-matrix MMA kernel runs on the work-group Flash kernel: when the score
// tensor of the decomposed graph exceeds `max_score_bytes` or, on OpenCL, the
// maximum buffer allocation of the device. On backends that prefer chunked
// prefill (`PrefersChunkedDecomposedPrefill`), the largest score chunk of
// F16 scores under `kMaxDecomposedSdpaScoreChunkBytes` is compared instead of
// the whole score tensor, so the work-group kernel only takes shapes whose
// chunks stay too large (e.g. plain multi-head attention with a long cache).
// This assumes a mask shared by the query heads: with a mask per query head,
// the decomposed graph keeps a single chunk. Tests lower `max_score_bytes` to
// run small prefill shapes on the work-group kernel.
bool UsesWorkGroupFlashPrefill(
    const ::ml_drift::GpuInfo& gpu_info, const ::ml_drift::BHWC& q_shape,
    const ::ml_drift::BHWC& k_shape,
    uint64_t max_score_bytes = kMaxDecomposedSdpaScoreBytes);

// Whether single-token decode may use the Flash-Decode kernels. Always true on
// Metal and OpenCL. On WebGPU, the work-group kernel must process the whole
// GQA group of a K/V head in one work group (`FlashDecodeConfig::heads ==
// q_heads / kv_heads`) so every K/V read is shared by all its query heads;
// otherwise (e.g. head dim 256 / 512 under the default 16 KB workgroup storage
// limit) decode keeps the decomposed graph.
bool UsesFlashDecodeForShape(const ::ml_drift::GpuInfo& gpu_info,
                             const ::ml_drift::BHWC& q_shape,
                             const ::ml_drift::BHWC& k_shape);

// Execution and work-group configuration for the Flash-Decode kernel.
struct FlashDecodeConfig {
  // Whether to use the 32-lane wave-SIMD reduction kernel (`ucl::WaveSum` /
  // `ucl::WaveMax` across `tuning.num_simd_groups` waves of 32 lanes) or the
  // work-group local-memory reduction kernel. Both kernels support GQA sibling
  // head grouping (`heads`) and split-K (`splits`).
  bool use_wave_simd = false;
  // Device-dependent launch parameters.
  FlashDecodeTuning tuning;
  // Query heads per work group (they share one K/V head).
  int heads = 1;
  // Number of work groups that split the keys of each query token and head
  // group. With more than one split, a combine kernel merges the partial
  // results.
  int splits = 1;
};

FlashDecodeConfig GetFlashDecodeConfig(const ::ml_drift::GpuInfo& gpu_info,
                                       const ::ml_drift::BHWC& q_shape,
                                       const ::ml_drift::BHWC& k_shape);

// Shape conditions of the Flash-Decode kernels (wave-SIMD or work-group), for
// query `q_shape` [b, heads, tokens, head_dim] and K cache `k_shape`
// [b, kv_heads, cache_size, head_dim]. The caller still has to check that K
// and V are BUFFER tensors in the packed `odml.cache_update` layout and the
// shape of a mask, if any.
bool IsSupportedFlashSdpaShape(const ::ml_drift::GpuInfo& gpu_info,
                               const ::ml_drift::BHWC& q_shape,
                               const ::ml_drift::BHWC& k_shape);

// Shape conditions of the wave-matrix MMA prefill kernel, for query `q_shape`
// and K cache `k_shape` as in `IsSupportedFlashSdpaShape`: the head dim is a
// positive multiple of 4 and at most 128 (32 channel slices), the query heads
// are a multiple of the K/V heads, and the cache holds whole blocks of 4 keys.
// The caller still has to check that K and V are BUFFER tensors in the packed
// `odml.cache_update` layout.
bool IsSupportedFlashPrefillShape(const ::ml_drift::BHWC& q_shape,
                                  const ::ml_drift::BHWC& k_shape);

// Whether `BuildSdpaTransposedGpuGraph` runs `odml.sdpa_transposed` as a fused
// kernel that bounds the keys of every query by `params` (active tokens and
// query start), so a BOOL causal mask (`is_causal`) can be pruned:
// - Prefill on Metal: the MMA prefill kernel when
//   `IsSupportedFlashPrefillShape` holds.
// - Prefill on OpenCL / WebGPU: the work-group kernel when
//   `UsesWorkGroupFlashPrefill` holds.
// - Single-token decode: the Flash-Decode kernels when
//   `UsesFlashDecodeForShape` holds.
// Requires K/V produced by `odml.cache_update` (`from_cache_update`), which
// the delegate stores as BUFFER tensors.
bool UsesFusedSdpaKernel(const ::ml_drift::GpuInfo& gpu_info,
                         const ::ml_drift::BHWC& q_shape,
                         const ::ml_drift::BHWC& k_shape, bool is_prefill,
                         bool from_cache_update);

}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_SDPA_TRANSPOSED_SUPPORT_H_
