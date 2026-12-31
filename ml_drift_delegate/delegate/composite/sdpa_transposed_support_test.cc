// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "ml_drift_delegate/delegate/composite/sdpa_transposed_support.h"

#include <string>
#include <utility>

#include "testing/base/public/gunit.h"
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift

namespace litert::ml_drift {
namespace {

::ml_drift::GpuInfo OpenClGpuInfo(::ml_drift::GpuVendor vendor) {
  ::ml_drift::GpuInfo gpu_info;
  gpu_info.vendor = vendor;
  gpu_info.gpu_api = ::ml_drift::GpuApi::kOpenCl;
  gpu_info.opencl_info.max_work_group_size_x = 1024;
  gpu_info.opencl_info.max_work_group_size_y = 1024;
  gpu_info.opencl_info.max_work_group_size_z = 1024;
  gpu_info.opencl_info.max_work_group_total_size = 1024;
  return gpu_info;
}

// Single-token decode query and K cache of a model with 8 query heads sharing
// 2 K/V heads (GQA group 4), e.g. Gemma 4 E4B.
constexpr int kQueryHeads = 8;
constexpr int kKvHeads = 2;

::ml_drift::BHWC QueryShape(int head_dim) {
  return ::ml_drift::BHWC(1, kQueryHeads, 1, head_dim);
}

::ml_drift::BHWC CacheShape(int cache_size, int head_dim) {
  return ::ml_drift::BHWC(1, kKvHeads, cache_size, head_dim);
}

TEST(SdpaTransposedSupportTest, AdrenoOpenClProcessesAtMostTwoHeadsPerGroup) {
  // With 4 heads per work group the Adreno 830 compiler limits the kernel to
  // 192 work items, fewer than the 256 it is launched with (b/578633071).
  const ::ml_drift::GpuInfo gpu_info =
      OpenClGpuInfo(::ml_drift::GpuVendor::kQualcomm);
  EXPECT_EQ(GetFlashDecodeTuning(gpu_info).max_heads_per_work_group, 2);

  for (const auto& [cache_size, head_dim] :
       {std::pair{512, 256}, std::pair{4096, 512}}) {
    const ::ml_drift::BHWC q_shape = QueryShape(head_dim);
    const ::ml_drift::BHWC k_shape = CacheShape(cache_size, head_dim);
    const FlashDecodeConfig config =
        GetFlashDecodeConfig(gpu_info, q_shape, k_shape);
    EXPECT_FALSE(config.use_wave_simd);
    EXPECT_EQ(config.heads, 2) << "head_dim=" << head_dim;
    EXPECT_EQ(config.tuning.threads, 256) << "head_dim=" << head_dim;
    EXPECT_TRUE(IsSupportedFlashSdpaShape(gpu_info, q_shape, k_shape))
        << "head_dim=" << head_dim;
  }
}

TEST(SdpaTransposedSupportTest, AdrenoOpenClScoresAtMostTwoKeysPerWorkItem) {
  // With 2 heads per work group and 4 keys per work item the Adreno 830
  // compiler limits the kernel to 192 work items, fewer than the 256 it is
  // launched with, so tuning finds no dispatch for 8K+ caches.
  const ::ml_drift::GpuInfo gpu_info =
      OpenClGpuInfo(::ml_drift::GpuVendor::kQualcomm);
  const FlashDecodeTuning tuning = GetFlashDecodeTuning(gpu_info);
  EXPECT_EQ(tuning.max_keys_per_thread, 2);
  EXPECT_EQ(MaxFlashDecodeKeysPerThread(tuning, /*heads=*/1), 2);
  EXPECT_EQ(MaxFlashDecodeKeysPerThread(tuning, /*heads=*/2), 2);

  for (const int cache_size : {8192, 16896, 32768}) {
    const ::ml_drift::BHWC q_shape = QueryShape(/*head_dim=*/256);
    const ::ml_drift::BHWC k_shape = CacheShape(cache_size, 256);
    const FlashDecodeConfig config =
        GetFlashDecodeConfig(gpu_info, q_shape, k_shape);
    EXPECT_EQ(MaxFlashDecodeKeysPerThread(config.tuning, config.heads), 2)
        << "cache_size=" << cache_size;
    EXPECT_TRUE(IsSupportedFlashSdpaShape(gpu_info, q_shape, k_shape))
        << "cache_size=" << cache_size;
  }
}

::ml_drift::GpuInfo AdrenoOpenClGpuInfo(const std::string& description) {
  ::ml_drift::GpuInfo gpu_info =
      OpenClGpuInfo(::ml_drift::GpuVendor::kQualcomm);
  ::ml_drift::GetGpuInfoFromDeviceDescription(
      description, ::ml_drift::GpuApi::kOpenCl, &gpu_info);
  return gpu_info;
}

TEST(SdpaTransposedSupportTest, LowEndAndOlderAdrenoOpenClUsesSmallerKernel) {
  // Low-end (1-CU, e.g. Adreno 610/702) and older (3xx-5xx) Adreno OpenCL GPUs
  // compile the 256-thread 2-head kernel below 256 work items (160 on Adreno
  // 610 for Qwen3-0.6B, b/578633071).
  for (const std::string& description : {
           "QUALCOMM Adreno(TM) QUALCOMM OpenCL C 2.0 Adreno(TM) 610",
           "QUALCOMM Adreno(TM) QUALCOMM OpenCL C 2.0 Adreno(TM) 702",
           "QUALCOMM Adreno(TM) QUALCOMM OpenCL C 2.0 Adreno(TM) 512",
           "QUALCOMM Adreno(TM) QUALCOMM OpenCL C 2.0 Adreno(TM) 430",
       }) {
    const ::ml_drift::GpuInfo gpu_info = AdrenoOpenClGpuInfo(description);
    const FlashDecodeTuning tuning = GetFlashDecodeTuning(gpu_info);
    EXPECT_EQ(tuning.threads, 128) << description;
    EXPECT_EQ(tuning.max_heads_per_work_group, 1) << description;
    EXPECT_EQ(tuning.max_keys_per_thread, 1) << description;
    EXPECT_EQ(MaxFlashDecodeKeysPerThread(tuning, /*heads=*/1), 1)
        << description;

    // Qwen3-0.6B decode (16 Q / 8 KV heads, head_dim=128, cache=2048).
    const ::ml_drift::BHWC qwen_q(1, 16, 1, 128);
    const ::ml_drift::BHWC qwen_k(1, 8, 2048, 128);
    const FlashDecodeConfig qwen_config =
        GetFlashDecodeConfig(gpu_info, qwen_q, qwen_k);
    EXPECT_EQ(qwen_config.tuning.threads, 128) << description;
    EXPECT_EQ(qwen_config.heads, 1) << description;
    EXPECT_EQ(qwen_config.splits, 3) << description;
    EXPECT_TRUE(IsSupportedFlashSdpaShape(gpu_info, qwen_q, qwen_k))
        << description;

    // Larger head dims up to 512 (128 slices) still divide 128 threads.
    for (const int head_dim : {256, 512}) {
      const ::ml_drift::BHWC q_shape = QueryShape(head_dim);
      const ::ml_drift::BHWC k_shape =
          CacheShape(/*cache_size=*/4096, head_dim);
      const FlashDecodeConfig config =
          GetFlashDecodeConfig(gpu_info, q_shape, k_shape);
      EXPECT_EQ(config.tuning.threads, 128)
          << description << " head_dim=" << head_dim;
      EXPECT_EQ(config.heads, 1) << description << " head_dim=" << head_dim;
      EXPECT_TRUE(IsSupportedFlashSdpaShape(gpu_info, q_shape, k_shape))
          << description << " head_dim=" << head_dim;
    }
  }

  // Respect an even lower device max work-group size.
  ::ml_drift::GpuInfo clamped = AdrenoOpenClGpuInfo(
      "QUALCOMM Adreno(TM) QUALCOMM OpenCL C 2.0 Adreno(TM) 610");
  clamped.opencl_info.max_work_group_total_size = 64;
  EXPECT_EQ(GetFlashDecodeTuning(clamped).threads, 64);
}

TEST(SdpaTransposedSupportTest, MultiCuAdrenoOpenClKeepsDefaultAdrenoTuning) {
  for (const std::string& description : {
           "QUALCOMM Adreno(TM) QUALCOMM OpenCL C 2.0 Adreno(TM) 640",
           "QUALCOMM Adreno(TM) 710 QUALCOMM OpenCL C 3.0 Adreno(TM) 710",
           "QUALCOMM Adreno(TM) 750 QUALCOMM OpenCL C 3.0 Adreno(TM) 750",
           "QUALCOMM Adreno(TM) 830 QUALCOMM OpenCL C 3.0 Adreno(TM) 830",
       }) {
    const ::ml_drift::GpuInfo gpu_info = AdrenoOpenClGpuInfo(description);
    const FlashDecodeTuning tuning = GetFlashDecodeTuning(gpu_info);
    EXPECT_EQ(tuning.threads, 256) << description;
    EXPECT_EQ(tuning.max_heads_per_work_group, 2) << description;
    EXPECT_EQ(tuning.max_keys_per_thread, 2) << description;
  }
}

TEST(SdpaTransposedSupportTest, OtherOpenClGpusScoreUpToFourKeysPerWorkItem) {
  const ::ml_drift::GpuInfo gpu_info =
      OpenClGpuInfo(::ml_drift::GpuVendor::kMali);
  const FlashDecodeTuning tuning = GetFlashDecodeTuning(gpu_info);
  EXPECT_EQ(tuning.max_keys_per_thread, 4);
  EXPECT_EQ(MaxFlashDecodeKeysPerThread(tuning, /*heads=*/2), 4);
  // The probabilities of a chunk stay within 8 KB of local memory.
  EXPECT_EQ(MaxFlashDecodeKeysPerThread(tuning, /*heads=*/4), 2);
}

TEST(SdpaTransposedSupportTest, OtherOpenClGpusProcessTheWholeGqaGroup) {
  const ::ml_drift::GpuInfo gpu_info =
      OpenClGpuInfo(::ml_drift::GpuVendor::kMali);
  EXPECT_EQ(GetFlashDecodeTuning(gpu_info).max_heads_per_work_group, 8);

  const ::ml_drift::BHWC q_shape = QueryShape(/*head_dim=*/256);
  const ::ml_drift::BHWC k_shape = CacheShape(/*cache_size=*/512, 256);
  const FlashDecodeConfig config =
      GetFlashDecodeConfig(gpu_info, q_shape, k_shape);
  EXPECT_EQ(config.heads, kQueryHeads / kKvHeads);
  EXPECT_EQ(config.tuning.threads, 256);
}

TEST(SdpaTransposedSupportTest, ThreadsAreClampedToTheDeviceLimit) {
  ::ml_drift::GpuInfo gpu_info = OpenClGpuInfo(::ml_drift::GpuVendor::kMali);
  gpu_info.opencl_info.max_work_group_total_size = 128;
  EXPECT_EQ(GetFlashDecodeTuning(gpu_info).threads, 128);
}

::ml_drift::GpuInfo AppleMetalGpuInfo() {
  ::ml_drift::GpuInfo gpu_info;
  gpu_info.vendor = ::ml_drift::GpuVendor::kApple;
  gpu_info.gpu_api = ::ml_drift::GpuApi::kMetal;
  gpu_info.apple_info = ::ml_drift::AppleInfo("apple m4 pro");
  gpu_info.supported_wave_sizes = {32};
  return gpu_info;
}

TEST(SdpaTransposedSupportTest, AppleMetalUsesTheSimdWorkGroupKernel) {
  const ::ml_drift::GpuInfo gpu_info = AppleMetalGpuInfo();
  const FlashDecodeTuning tuning = GetFlashDecodeTuning(gpu_info);
  EXPECT_TRUE(tuning.simd_work_group);
  EXPECT_EQ(tuning.max_heads_per_work_group, 4);
  EXPECT_EQ(tuning.lanes_per_key, 4);
  EXPECT_EQ(tuning.target_work_groups, 40);

  // Gemma 4 26B-A4B global attention: 16 query heads share 2 K/V heads of head
  // dim 512. At a 4K cache (16 MiB of K/V), 4 heads per work group, 4 lanes per
  // key and 10 splits give 40 work groups.
  const ::ml_drift::BHWC q_shape(1, 16, 1, 512);
  const FlashDecodeConfig short_config = GetFlashDecodeConfig(
      gpu_info, q_shape, ::ml_drift::BHWC(1, 2, 4096, 512));
  EXPECT_FALSE(short_config.use_wave_simd);
  EXPECT_TRUE(short_config.tuning.simd_work_group);
  EXPECT_EQ(short_config.heads, 4);
  EXPECT_EQ(short_config.tuning.lanes_per_key, 4);
  EXPECT_EQ(short_config.splits, 10);
  EXPECT_TRUE(IsSupportedFlashSdpaShape(gpu_info, q_shape,
                                        ::ml_drift::BHWC(1, 2, 4096, 512)));

  // At 32K and 64K caches (>= 32 MiB of K/V), all 8 GQA heads share one work
  // group with one lane per key so the K/V cache is read from DRAM once; 20
  // splits keep 40 work groups on the 20-core M4 Pro.
  for (const int cache_size : {32768, 65536}) {
    const ::ml_drift::BHWC k_shape(1, 2, cache_size, 512);
    const FlashDecodeConfig long_config =
        GetFlashDecodeConfig(gpu_info, q_shape, k_shape);
    EXPECT_FALSE(long_config.use_wave_simd) << "cache_size=" << cache_size;
    EXPECT_TRUE(long_config.tuning.simd_work_group)
        << "cache_size=" << cache_size;
    EXPECT_EQ(long_config.heads, 8) << "cache_size=" << cache_size;
    EXPECT_EQ(long_config.tuning.lanes_per_key, 1)
        << "cache_size=" << cache_size;
    EXPECT_EQ(long_config.splits, 20) << "cache_size=" << cache_size;
    EXPECT_TRUE(IsSupportedFlashSdpaShape(gpu_info, q_shape, k_shape))
        << "cache_size=" << cache_size;
  }

  // On a 40-core Apple M5 Max, `target_work_groups` scales to 80 (2 work groups
  // per GPU core), giving 40 splits across the 2 head groups at 32K and 64K.
  ::ml_drift::GpuInfo m5_max = gpu_info;
  m5_max.apple_info = ::ml_drift::AppleInfo("apple m5 max");
  EXPECT_EQ(GetFlashDecodeTuning(m5_max).target_work_groups, 80);
  const FlashDecodeConfig m5_max_64k = GetFlashDecodeConfig(
      m5_max, q_shape, ::ml_drift::BHWC(1, 2, 65536, 512));
  EXPECT_EQ(m5_max_64k.heads, 8);
  EXPECT_EQ(m5_max_64k.tuning.lanes_per_key, 1);
  EXPECT_EQ(m5_max_64k.splits, 40);

  // Head dim 128 keeps the wave-SIMD kernel.
  EXPECT_TRUE(GetFlashDecodeConfig(gpu_info, ::ml_drift::BHWC(1, 16, 1, 128),
                                   ::ml_drift::BHWC(1, 8, 1280, 128))
                  .use_wave_simd);
}

TEST(SdpaTransposedSupportTest, SimdWorkGroupSplitsKeysAcrossDividingLanes) {
  const ::ml_drift::GpuInfo gpu_info = AppleMetalGpuInfo();
  for (const auto& [head_dim, lanes] :
       {std::pair{4, 1}, std::pair{8, 2}, std::pair{16, 4}, std::pair{24, 2},
        std::pair{256, 4}}) {
    const FlashDecodeConfig config = GetFlashDecodeConfig(
        gpu_info, QueryShape(head_dim), CacheShape(1024, head_dim));
    EXPECT_EQ(config.tuning.lanes_per_key, lanes) << "head_dim=" << head_dim;
  }
}

TEST(SdpaTransposedSupportTest, SimdWorkGroupLocalMemoryBytes) {
  FlashDecodeTuning tuning = GetFlashDecodeTuning(AppleMetalGpuInfo());
  ASSERT_EQ(tuning.threads, 256);
  // 4 heads of head dim 512: float4 query slices (4 * 128 * 16 B), the scores
  // of 256 keys (4 * 256 * 4 B) and 2 * 4 * 8 SIMD-group values. The output
  // accumulators reuse the score buffer.
  EXPECT_TRUE(SimdWorkGroupAccumulatorsReuseScores(4));
  EXPECT_EQ(FlashDecodeLocalMemoryBytes(tuning, /*heads=*/4, /*slices=*/128),
            8192 + 4096 + 256);
  // 2 heads of head dim 256 need separate float4 accumulators (256 * 16 B).
  EXPECT_FALSE(SimdWorkGroupAccumulatorsReuseScores(2));
  EXPECT_EQ(FlashDecodeLocalMemoryBytes(tuning, /*heads=*/2, /*slices=*/64),
            2048 + 2048 + 128 + 4096);
  // The portable kernel needs 25,088 B for the first config.
  tuning.simd_work_group = false;
  EXPECT_EQ(FlashDecodeLocalMemoryBytes(tuning, /*heads=*/4, /*slices=*/128),
            25088);
}

TEST(SdpaTransposedSupportTest,
     MetalWave32UsesWaveSimdForHeadDims64To256AndNonDividingUpTo512) {
  ::ml_drift::GpuInfo gpu_info = AppleMetalGpuInfo();
  gpu_info.apple_info = ::ml_drift::AppleInfo("apple m4 pro");
  gpu_info.metal_info.language_version =
      ::ml_drift::MetalLanguageVersion::kMetal3_0;
  gpu_info.metal_info.max_work_group_size_x = 1024;
  gpu_info.metal_info.max_work_group_size_y = 1024;
  gpu_info.metal_info.max_work_group_size_z = 1024;

  for (int head_dim : {64, 96, 128, 192, 256, 384}) {
    const ::ml_drift::BHWC q_shape = QueryShape(head_dim);
    const ::ml_drift::BHWC k_shape = CacheShape(/*cache_size=*/1024, head_dim);
    const FlashDecodeConfig config =
        GetFlashDecodeConfig(gpu_info, q_shape, k_shape);
    const int expected_heads = head_dim <= 128 ? 4 : (head_dim <= 256 ? 2 : 1);
    EXPECT_TRUE(config.use_wave_simd) << "head_dim=" << head_dim;
    EXPECT_EQ(config.heads, expected_heads) << "head_dim=" << head_dim;
    EXPECT_GE(config.splits, 1) << "head_dim=" << head_dim;
    EXPECT_TRUE(IsSupportedFlashSdpaShape(gpu_info, q_shape, k_shape))
        << "head_dim=" << head_dim;
  }

  // Head dim 512 (128 slices, divides 256 threads) stays on the 4-head SIMD
  // work-group kernel.
  const FlashDecodeConfig hd512 = GetFlashDecodeConfig(
      gpu_info, QueryShape(/*head_dim=*/512), CacheShape(1024, 512));
  EXPECT_FALSE(hd512.use_wave_simd);
  EXPECT_TRUE(hd512.tuning.simd_work_group);
}

TEST(SdpaTransposedSupportTest,
     MetalWave32GroupsGqaHeadsAndSplitsAcrossComputeUnits) {
  ::ml_drift::GpuInfo gpu_info;
  gpu_info.vendor = ::ml_drift::GpuVendor::kApple;
  gpu_info.gpu_api = ::ml_drift::GpuApi::kMetal;
  gpu_info.apple_info = ::ml_drift::AppleInfo("apple m4 pro");
  gpu_info.supported_wave_sizes = {32};
  gpu_info.metal_info.language_version =
      ::ml_drift::MetalLanguageVersion::kMetal3_0;
  gpu_info.metal_info.max_work_group_size_x = 1024;
  gpu_info.metal_info.max_work_group_size_y = 1024;
  gpu_info.metal_info.max_work_group_size_z = 1024;

  // Qwen3.5-0.8B decode: 8 query heads sharing 2 K/V heads (GQA group 4) at
  // head dim 256 on 20-core M4 Pro -> 2 heads/WG (4 head groups) x 5 splits =
  // 20 work groups with 8 SIMD groups each.
  const FlashDecodeConfig qwen35_1k = GetFlashDecodeConfig(
      gpu_info, QueryShape(/*head_dim=*/256), CacheShape(1280, 256));
  EXPECT_TRUE(qwen35_1k.use_wave_simd);
  EXPECT_EQ(qwen35_1k.heads, 2);
  EXPECT_EQ(qwen35_1k.splits, 5);
  EXPECT_EQ(qwen35_1k.tuning.num_simd_groups, 8);

  // At head dim 128 (1 slice per lane), all 4 GQA heads share one work group
  // (2 head groups x 5 splits at 1280 cache, or 10 splits at 2560 cache).
  const FlashDecodeConfig hd128_2k = GetFlashDecodeConfig(
      gpu_info, QueryShape(/*head_dim=*/128), CacheShape(2560, 128));
  EXPECT_TRUE(hd128_2k.use_wave_simd);
  EXPECT_EQ(hd128_2k.heads, 4);
  EXPECT_EQ(hd128_2k.splits, 10);
  EXPECT_EQ(hd128_2k.tuning.num_simd_groups, 8);

  // Small caches (< 256 keys) keep a single split.
  const FlashDecodeConfig small_cache = GetFlashDecodeConfig(
      gpu_info, QueryShape(/*head_dim=*/256), CacheShape(64, 256));
  EXPECT_TRUE(small_cache.use_wave_simd);
  EXPECT_EQ(small_cache.heads, 2);
  EXPECT_EQ(small_cache.splits, 1);
}

TEST(SdpaTransposedSupportTest,
     MetalWave32KeepsOneHeadPerWorkGroupWhenQueryHeadsFillTheGpu) {
  ::ml_drift::GpuInfo gpu_info;
  gpu_info.vendor = ::ml_drift::GpuVendor::kApple;
  gpu_info.gpu_api = ::ml_drift::GpuApi::kMetal;
  gpu_info.apple_info = ::ml_drift::AppleInfo("apple m4 pro");
  gpu_info.supported_wave_sizes = {32};
  gpu_info.metal_info.language_version =
      ::ml_drift::MetalLanguageVersion::kMetal3_0;
  gpu_info.metal_info.max_work_group_size_x = 1024;
  gpu_info.metal_info.max_work_group_size_y = 1024;
  gpu_info.metal_info.max_work_group_size_z = 1024;

  // Qwen3-0.6B / Qwen3-4B decode: 16 or 32 query heads (GQA group 2 or 4) at
  // head dim 128 already fill the 20 cores of M4 Pro with one query head per
  // work group. GQA groups below `kWaveSimdGqaSplitMinGroupSize` keep this
  // config at any cache size (see
  // MetalWave32KeepsSmallGqaGroupsAndMhaUngroupedForLongCaches).
  for (const auto& [q_heads, kv_heads] : {std::pair{16, 8}, std::pair{32, 8}}) {
    const FlashDecodeConfig qwen3 =
        GetFlashDecodeConfig(gpu_info, ::ml_drift::BHWC(1, q_heads, 1, 128),
                             ::ml_drift::BHWC(1, kv_heads, 2560, 128));
    EXPECT_TRUE(qwen3.use_wave_simd) << "q_heads=" << q_heads;
    EXPECT_EQ(qwen3.heads, 1) << "q_heads=" << q_heads;
    EXPECT_EQ(qwen3.splits, 1) << "q_heads=" << q_heads;
    EXPECT_EQ(qwen3.tuning.num_simd_groups, 16) << "q_heads=" << q_heads;
  }

  // Qwen3.5-0.8B (8 query heads) fills a 10-core M4.
  gpu_info.apple_info = ::ml_drift::AppleInfo("apple m4");
  const FlashDecodeConfig qwen35_m4 = GetFlashDecodeConfig(
      gpu_info, QueryShape(/*head_dim=*/256), CacheShape(1280, 256));
  EXPECT_TRUE(qwen35_m4.use_wave_simd);
  EXPECT_EQ(qwen35_m4.heads, 1);
  EXPECT_EQ(qwen35_m4.splits, 1);
  EXPECT_EQ(qwen35_m4.tuning.num_simd_groups, 16);
}

::ml_drift::GpuInfo AppleMetalWave32GpuInfo(const std::string& gpu_name) {
  ::ml_drift::GpuInfo gpu_info = AppleMetalGpuInfo();
  gpu_info.apple_info = ::ml_drift::AppleInfo(gpu_name);
  gpu_info.metal_info.language_version =
      ::ml_drift::MetalLanguageVersion::kMetal3_0;
  gpu_info.metal_info.max_work_group_size_x = 1024;
  gpu_info.metal_info.max_work_group_size_y = 1024;
  gpu_info.metal_info.max_work_group_size_z = 1024;
  return gpu_info;
}

TEST(SdpaTransposedSupportTest,
     MetalWave32GroupsGqa16HeadsAndSplitsLongCachesWhenQueryHeadsFillTheGpu) {
  const ::ml_drift::GpuInfo gpu_info = AppleMetalWave32GpuInfo("apple m5 max");
  ASSERT_EQ(gpu_info.GetComputeUnitsCount(), 40);

  // 32 query heads sharing 2 K/V heads (GQA group 16) of head dim 128 fill the
  // 40-core M5 Max with one query head per work group. From 16 MiB of K/V (a
  // 16K cache), 4 GQA heads share a work group (8 head groups) and the keys
  // are split into ceil(4 * 40 / 8) = 20 parts.
  const ::ml_drift::BHWC q_shape(1, 32, 1, 128);
  for (const int cache_size : {16384, 32768, 131072}) {
    const FlashDecodeConfig config = GetFlashDecodeConfig(
        gpu_info, q_shape, ::ml_drift::BHWC(1, 2, cache_size, 128));
    EXPECT_TRUE(config.use_wave_simd) << "cache_size=" << cache_size;
    EXPECT_EQ(config.heads, 4) << "cache_size=" << cache_size;
    EXPECT_EQ(config.splits, 20) << "cache_size=" << cache_size;
    EXPECT_EQ(config.tuning.num_simd_groups, 8) << "cache_size=" << cache_size;
  }

  // Below 16 MiB of K/V (4K and 8K caches, and one key below 16K) the query
  // heads keep one work group each with a single split.
  for (const int cache_size : {4096, 8192, 16383}) {
    const FlashDecodeConfig config = GetFlashDecodeConfig(
        gpu_info, q_shape, ::ml_drift::BHWC(1, 2, cache_size, 128));
    EXPECT_TRUE(config.use_wave_simd) << "cache_size=" << cache_size;
    EXPECT_EQ(config.heads, 1) << "cache_size=" << cache_size;
    EXPECT_EQ(config.splits, 1) << "cache_size=" << cache_size;
    EXPECT_EQ(config.tuning.num_simd_groups, 16) << "cache_size=" << cache_size;
  }

  // Splits keep at least 256 keys each: 8 batches of a 2K cache reach 16 MiB,
  // but 2048 keys allow only 8 splits instead of 20.
  const FlashDecodeConfig batched = GetFlashDecodeConfig(
      gpu_info, ::ml_drift::BHWC(8, 32, 1, 128),
      ::ml_drift::BHWC(8, 2, 2048, 128));
  EXPECT_TRUE(batched.use_wave_simd);
  EXPECT_EQ(batched.heads, 4);
  EXPECT_EQ(batched.splits, 8);
}

TEST(SdpaTransposedSupportTest,
     MetalWave32KeepsSmallGqaGroupsAndMhaUngroupedForLongCaches) {
  const ::ml_drift::GpuInfo m4_pro = AppleMetalWave32GpuInfo("apple m4 pro");
  const ::ml_drift::GpuInfo m5_max = AppleMetalWave32GpuInfo("apple m5 max");
  ASSERT_EQ(m4_pro.GetComputeUnitsCount(), 20);
  ASSERT_EQ(m5_max.GetComputeUnitsCount(), 40);

  // Qwen3-0.6B (16 query heads sharing 8 K/V heads, GQA group 2, head dim 128)
  // at a 4K cache has 16 MiB of K/V. Its query heads fill the 20-core M4 Pro,
  // so it keeps one query head per work group and a single split.
  const ::ml_drift::BHWC qwen3_q(1, 16, 1, 128);
  const ::ml_drift::BHWC qwen3_k(1, 8, 4096, 128);
  const FlashDecodeConfig qwen3_m4_pro =
      GetFlashDecodeConfig(m4_pro, qwen3_q, qwen3_k);
  EXPECT_TRUE(qwen3_m4_pro.use_wave_simd);
  EXPECT_EQ(qwen3_m4_pro.heads, 1);
  EXPECT_EQ(qwen3_m4_pro.splits, 1);
  EXPECT_EQ(qwen3_m4_pro.tuning.num_simd_groups, 16);
  // On the 40-core M5 Max its query heads do not fill the GPU, so it keeps
  // grouping 2 heads (8 head groups) with ceil(40 / 8) = 5 splits.
  const FlashDecodeConfig qwen3_m5_max =
      GetFlashDecodeConfig(m5_max, qwen3_q, qwen3_k);
  EXPECT_TRUE(qwen3_m5_max.use_wave_simd);
  EXPECT_EQ(qwen3_m5_max.heads, 2);
  EXPECT_EQ(qwen3_m5_max.splits, 5);
  EXPECT_EQ(qwen3_m5_max.tuning.num_simd_groups, 8);

  // Gemma 4 31B local attention (32 query heads sharing 16 K/V heads of head
  // dim 256) at a 4K window has 64 MiB of K/V and keeps one query head per
  // work group on M5 Max.
  const FlashDecodeConfig gemma4_local =
      GetFlashDecodeConfig(m5_max, ::ml_drift::BHWC(1, 32, 1, 256),
                           ::ml_drift::BHWC(1, 16, 4096, 256));
  EXPECT_TRUE(gemma4_local.use_wave_simd);
  EXPECT_EQ(gemma4_local.heads, 1);
  EXPECT_EQ(gemma4_local.splits, 1);
  EXPECT_EQ(gemma4_local.tuning.num_simd_groups, 16);

  // Multi-head attention (32 query and K/V heads of head dim 128) with an 8K
  // cache (128 MiB of K/V) keeps one query head per work group on M5 Max.
  const FlashDecodeConfig mha =
      GetFlashDecodeConfig(m5_max, ::ml_drift::BHWC(1, 32, 1, 128),
                           ::ml_drift::BHWC(1, 32, 8192, 128));
  EXPECT_TRUE(mha.use_wave_simd);
  EXPECT_EQ(mha.heads, 1);
  EXPECT_EQ(mha.splits, 1);
  EXPECT_EQ(mha.tuning.num_simd_groups, 16);

  // GQA group 8 (32 query heads sharing 4 K/V heads) with a 32K cache keeps
  // one query head per work group too.
  const FlashDecodeConfig gqa8 =
      GetFlashDecodeConfig(m5_max, ::ml_drift::BHWC(1, 32, 1, 128),
                           ::ml_drift::BHWC(1, 4, 32768, 128));
  EXPECT_TRUE(gqa8.use_wave_simd);
  EXPECT_EQ(gqa8.heads, 1);
  EXPECT_EQ(gqa8.splits, 1);
}

::ml_drift::GpuInfo Apple10Metal4GpuInfo() {
  ::ml_drift::GpuInfo gpu_info = AppleMetalGpuInfo();
  gpu_info.apple_info = ::ml_drift::AppleInfo("apple m5 max");
  gpu_info.metal_info.language_version =
      ::ml_drift::MetalLanguageVersion::kMetal4_0;
  gpu_info.metal_info.supports_mpp_cooperative_tensor_inputs = true;
  gpu_info.metal_info.has_bugs_with_mpp = false;
  return gpu_info;
}

TEST(SdpaTransposedSupportTest,
     Metal4MppFlashPrefillRequiresApple10Metal4AndHeadDim64Or128) {
  const ::ml_drift::GpuInfo m5_metal4 = Apple10Metal4GpuInfo();
  EXPECT_TRUE(SupportsMetal4MppFlashPrefill(
      m5_metal4, ::ml_drift::BHWC(1, 32, 1024, 64)));
  EXPECT_TRUE(SupportsMetal4MppFlashPrefill(
      m5_metal4, ::ml_drift::BHWC(1, 16, 1024, 128)));

  for (int unsupported_head_dim : {8, 32, 80, 96, 256, 512}) {
    EXPECT_FALSE(SupportsMetal4MppFlashPrefill(
        m5_metal4, ::ml_drift::BHWC(1, 16, 1024, unsupported_head_dim)))
        << "head_dim=" << unsupported_head_dim;
  }

  // Apple9 (M4) stays on the 8x8 simdgroup_matrix prefill kernel.
  ::ml_drift::GpuInfo m4_metal4 = m5_metal4;
  m4_metal4.apple_info = ::ml_drift::AppleInfo("apple m4 pro");
  EXPECT_FALSE(SupportsMetal4MppFlashPrefill(
      m4_metal4, ::ml_drift::BHWC(1, 32, 1024, 64)));

  // Older MSL versions stay on the 8x8 kernel.
  ::ml_drift::GpuInfo m5_metal32 = m5_metal4;
  m5_metal32.metal_info.language_version =
      ::ml_drift::MetalLanguageVersion::kMetal3_2;
  EXPECT_FALSE(SupportsMetal4MppFlashPrefill(
      m5_metal32, ::ml_drift::BHWC(1, 32, 1024, 64)));

  // Cooperative tensor input support and bug-free MPP driver are required.
  ::ml_drift::GpuInfo no_coop = m5_metal4;
  no_coop.metal_info.supports_mpp_cooperative_tensor_inputs = false;
  EXPECT_FALSE(SupportsMetal4MppFlashPrefill(
      no_coop, ::ml_drift::BHWC(1, 32, 1024, 64)));

  ::ml_drift::GpuInfo buggy_mpp = m5_metal4;
  buggy_mpp.metal_info.has_bugs_with_mpp = true;
  EXPECT_FALSE(SupportsMetal4MppFlashPrefill(
      buggy_mpp, ::ml_drift::BHWC(1, 32, 1024, 64)));

  // Non-Metal backends never select Metal 4 MPP.
  EXPECT_FALSE(SupportsMetal4MppFlashPrefill(
      OpenClGpuInfo(::ml_drift::GpuVendor::kQualcomm),
      ::ml_drift::BHWC(1, 32, 1024, 64)));
}

}  // namespace
}  // namespace litert::ml_drift
