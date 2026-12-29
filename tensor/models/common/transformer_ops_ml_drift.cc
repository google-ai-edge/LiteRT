/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensor/models/common/transformer_ops_ml_drift.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_replace.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/weights_layout.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "ml_drift/common/util.h"  // from @ml_drift
#include "tensor/backends/ml_drift/arithmetic_ml_drift.h"
#include "tensor/backends/ml_drift/ml_drift_helpers.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/internal/graph.h"
#include "tensor/models/common/transformer_ops_graph.h"
#include "tensor/utils/macros.h"
#include "tensor/utils/memory_utils.h"

namespace litert::tensor::graph {

void ResolveWaveSimd(const ::ml_drift::GpuInfo& gpu_info, std::string* code) {
  const std::string kExtDecl =
      "#pragma OPENCL EXTENSION ucl_wave_simd: enable\n";
  const size_t ext_pos = code->find(kExtDecl);
  if (ext_pos != std::string::npos) {
    std::string patch;
    if (gpu_info.IsApiOpenCl()) {
      if (gpu_info.opencl_info.cl_version ==
              ::ml_drift::OpenClVersion::kCl2_0 ||
          gpu_info.SupportsExtension("cl_khr_subgroups")) {
        patch = "#pragma OPENCL EXTENSION cl_khr_subgroups : enable\n";
      } else if (gpu_info.SupportsExtension("cl_intel_subgroups")) {
        patch = "#pragma OPENCL EXTENSION cl_intel_subgroups : enable\n";
      }
      if (gpu_info.SupportsExtension("cl_khr_subgroup_extended_types")) {
        absl::StrAppend(
            &patch,
            "#pragma OPENCL EXTENSION cl_khr_subgroup_extended_types : "
            "enable\n");
      }
      if (gpu_info.SupportsExtension("cl_khr_subgroup_shuffle")) {
        absl::StrAppend(
            &patch,
            "#pragma OPENCL EXTENSION cl_khr_subgroup_shuffle : enable\n");
      }
    } else if (gpu_info.IsGlsl()) {
      patch =
          "#extension GL_KHR_shader_subgroup_arithmetic : require\n"
          "#extension GL_KHR_shader_subgroup_shuffle : require\n";
      if (gpu_info.IsGlslSupportsExplicitFp16()) {
        absl::StrAppend(
            &patch,
            "#extension GL_EXT_shader_subgroup_extended_types_float16 : "
            "require\n");
      }
    } else if (gpu_info.IsApiWebGpu()) {
      patch = "enable subgroups;\n";
      if (gpu_info.webgpu_info.supports_fp16) {
        absl::StrAppend(&patch, "enable f16;\n");
      }
    }
    code->replace(ext_pos, kExtDecl.size(), patch);
  }

  absl::string_view wave_sum = "sub_group_reduce_add";
  absl::string_view wave_max = "sub_group_reduce_max";
  absl::string_view wave_broadcast = "sub_group_broadcast";
  absl::string_view wave_shuffle = "sub_group_shuffle";
  absl::string_view wave_shuffle_xor = "sub_group_shuffle_xor";
  if (gpu_info.IsApiMetal()) {
    wave_sum = "simd_sum";
    wave_max = "simd_max";
    wave_broadcast = "simd_broadcast";
    wave_shuffle = "simd_shuffle";
    wave_shuffle_xor = "simd_shuffle_xor";
  } else if (gpu_info.IsGlsl() || gpu_info.IsApiWebGpu()) {
    wave_sum = "subgroupAdd";
    wave_max = "subgroupMax";
    wave_broadcast = "subgroupBroadcast";
    wave_shuffle = "subgroupShuffle";
    wave_shuffle_xor = "subgroupShuffleXor";
  }
  absl::StrReplaceAll({{"ucl::WaveSum", wave_sum},
                       {"ucl::WaveMax", wave_max},
                       {"ucl::WaveBroadcast", wave_broadcast},
                       {"ucl::WaveShuffleXor", wave_shuffle_xor}},
                      code);
  absl::StrReplaceAll({{"ucl::WaveShuffle", wave_shuffle}}, code);
}

namespace {

bool SupportsAppleMetalSimdGroup(const ::ml_drift::GpuInfo& gpu_info) {
  return gpu_info.IsApiMetal() && gpu_info.IsApple() &&
         !gpu_info.metal_info.is_simulator &&
         !gpu_info.apple_info.IsFamilyOrLower(
             ::ml_drift::AppleInfo::Family::kApple6) &&
         gpu_info.metal_info.IsMslVersionEqualOrHigher(2, 2);
}

// Whether an OpenCL GPU supports subgroups (OpenCL 2.0, `cl_khr_subgroups`, or
// `cl_intel_subgroups`).
bool HasOpenClSubgroups(const ::ml_drift::GpuInfo& gpu_info) {
  return gpu_info.opencl_info.cl_version == ::ml_drift::OpenClVersion::kCl2_0 ||
         gpu_info.SupportsExtension("cl_khr_subgroups") ||
         gpu_info.SupportsExtension("cl_intel_subgroups");
}

}  // namespace

bool SupportsWave32Vec4Shuffle(const ::ml_drift::GpuInfo& gpu_info) {
  if (gpu_info.IsApiMetal()) {
    if (gpu_info.IsApple()) return SupportsAppleMetalSimdGroup(gpu_info);
    return gpu_info.IsWaveSizeEqualTo32() &&
           gpu_info.metal_info.IsMslVersionEqualOrHigher(2, 1);
  }
  if (gpu_info.IsApiWebGpu()) {
    return gpu_info.IsWaveSizeEqualTo32() &&
           gpu_info.webgpu_info.supports_subgroups;
  }
  if (gpu_info.IsApiOpenCl()) {
    return gpu_info.IsWaveSizeEqualTo32() && HasOpenClSubgroups(gpu_info) &&
           gpu_info.SupportsExtension("cl_khr_subgroup_shuffle") &&
           gpu_info.SupportsExtension("cl_khr_subgroup_extended_types");
  }
  if (gpu_info.IsGlsl()) {
    return gpu_info.IsWaveSizeEqualTo32() &&
           gpu_info.SupportsExtension("GL_KHR_shader_subgroup_shuffle");
  }
  return false;
}

bool SupportsDecodeSdpaHead128(const ::ml_drift::GpuInfo& gpu_info) {
  if (gpu_info.IsApiOpenCl() && gpu_info.IsAdreno() &&
      (gpu_info.adreno_info.IsAdreno7xx() ||
       gpu_info.adreno_info.adreno_gpu == ::ml_drift::AdrenoGpu::kAdreno840 ||
       gpu_info.adreno_info.adreno_gpu == ::ml_drift::AdrenoGpu::kAdreno850)) {
    return false;
  }
  return true;
}

namespace {

// `SupportsWave32Vec4Shuffle` for kernels that reduce across exactly one
// 32-lane subgroup with `WaveShuffleXor` and have no cross-subgroup fallback:
// also requires that every subgroup is 32 lanes wide (Apple Metal GPUs always
// run 32-wide SIMD-groups) and, on WebGPU, that the subgroups feature is
// enabled with a minimum subgroup size of 32.
bool SupportsExactWave32Shuffle(const ::ml_drift::GpuInfo& gpu_info) {
  if (!SupportsWave32Vec4Shuffle(gpu_info)) return false;
  if (gpu_info.IsApiMetal()) {
    return gpu_info.IsApple() && (gpu_info.supported_wave_sizes.empty() ||
                                  gpu_info.IsWaveSizeEqualTo32());
  }
  if (gpu_info.IsApiWebGpu()) {
    return gpu_info.webgpu_info.supports_subgroups &&
           gpu_info.webgpu_info.min_subgroup_size >= 32 &&
           gpu_info.IsWaveSizeEqualTo32();
  }
  return gpu_info.IsWaveSizeEqualTo32();
}

}  // namespace

bool ExceedsWebGpuStorageBufferLimit(const ::ml_drift::GpuInfo& gpu_info,
                                     int num_storage_buffers) {
  if (!gpu_info.IsApiWebGpu()) return false;
  // Never assume less than the spec minimum, in case the limit is unreported.
  constexpr int kWebGpuMinStorageBuffersPerStage = 8;
  const int limit = std::max<int>(
      kWebGpuMinStorageBuffersPerStage,
      static_cast<int>(
          gpu_info.webgpu_info.max_storage_buffers_per_shader_stage));
  return num_storage_buffers > limit;
}

GroupedMoeKernels SelectGroupedMoeKernels(const ::ml_drift::GpuInfo& gpu_info,
                                          bool int4_gate_up, bool int4_down,
                                          int hidden_size, int moe_inter) {
  // Apple GPUs: the INT4 grouped projections run on 8x8 SIMD-group matrices.
  // 128-thread workgroups own 128 output rows (32 per SIMD group, as 4 8x8
  // accumulator blocks per matrix) of one tile of `tile` pairs: every lane
  // dequantizes one row's 32-channel block into local memory (half), then the
  // SIMD group multiplies the tile's staged input rows (half, `[pair][k]`) by
  // the transposed weight blocks into FP32 accumulators.
  const bool wave_moe = [&] {
    if (!gpu_info.IsApiMetal() || !gpu_info.IsApple()) return false;
    if (const char* env = std::getenv("LRT_MOE_WAVE"); env != nullptr) {
      if (absl::string_view(env) == "0") return false;
    }
    // The kernels multiply half inputs into FP32 accumulators. ML Drift lists
    // only same-type 8x8 SIMD-group matrix ops for Metal, all gated on the same
    // Apple SIMD-group matrix support, so the half query stands for it.
    return gpu_info.SupportsWaveMatMulOp(::ml_drift::WaveMatMulOpDescriptor{
        /*m_size=*/8, /*n_size=*/8, /*k_size=*/8,
        /*left_type=*/::ml_drift::DataType::kFloat16,
        /*right_type=*/::ml_drift::DataType::kFloat16,
        /*result_type=*/::ml_drift::DataType::kFloat16});
  }();
  auto wave_ok = [&](bool int4, int k, int n_rows) {
    return wave_moe && int4 && k % 256 == 0 && n_rows % 128 == 0;
  };
  // M5+ (MetalPerformancePrimitives) 32-pair tiles on the neural accelerators
  // for INT4 experts (`LRT_MOE_MPP=0` falls back to the SIMD-group kernels).
  const bool mpp_moe = [&] {
    if (!gpu_info.IsApiMetal() || !gpu_info.IsApple() ||
        gpu_info.apple_info.gpu_family <
            ::ml_drift::AppleInfo::Family::kApple10 ||
        !gpu_info.metal_info.IsMslVersionEqualOrHigher(4, 0) ||
        gpu_info.metal_info.has_bugs_with_mpp) {
      return false;
    }
    const char* env = std::getenv("LRT_MOE_MPP");
    return env == nullptr || absl::string_view(env) != "0";
  }();
  GroupedMoeKernels kernels;
  kernels.mpp = mpp_moe && int4_gate_up && int4_down &&
                hidden_size % 128 == 0 && moe_inter % 64 == 0;
  kernels.wave_up = wave_ok(int4_gate_up, hidden_size, moe_inter);
  kernels.wave_down = wave_ok(int4_down, moe_inter, hidden_size);
  // Pairs per tile: 32 on MPP, 16 (two 8-row left matrices) when both
  // projections run on SIMD-group matrices, 8 otherwise.
  if (kernels.mpp) {
    kernels.tile = 32;
  } else if (kernels.wave_up && kernels.wave_down) {
    kernels.tile = 16;
  }
  return kernels;
}

namespace {

using MlDriftTensorHandle = ::ml_drift::GpuModelBuilder::TensorHandle;

// Returns true for 3D/4D HWC/BHWC tensor descriptors (rejecting linear, 5D
// depth, and other non-spatial layouts).
bool HasHwcOrBhwcLayout(const ml_drift::TensorDescriptor& desc) {
  const ml_drift::Layout layout = desc.GetLayout();
  return layout == ml_drift::Layout::kHWC || layout == ml_drift::Layout::kBHWC;
}

// Validates that `a * b * c` (with `a, b, c > 0`) fits in 32-bit `int`.
absl::Status CheckGridProductFitsInt(absl::string_view op_name,
                                     absl::string_view dim_desc, int64_t a,
                                     int64_t b, int64_t c = 1) {
  constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
  auto overflow_err = [&]() {
    return absl::InvalidArgumentError(
        absl::StrCat(op_name, " grid size ", dim_desc, " overflows int: ", a,
                     " * ", b, " * ", c));
  };
  if (a <= 0 || b <= 0 || c <= 0 || a > kMaxInt / b) {
    return overflow_err();
  }
  const int64_t ab = a * b;
  if (ab > kMaxInt / c) {
    return overflow_err();
  }
  return absl::OkStatus();
}

// Count one selected path per GQA operation, not one per GPU dispatch. Record
// the first rejection for each prefill family only when it is considered.
void RecordSdpaDecision(const MlDriftBuildContext& ctx, absl::string_view key) {
  if (ctx.sdpa_stats != nullptr) ctx.sdpa_stats->Record(key);
}

// Record resolved values, not overrides: the kernel may clamp a split count,
// cap grouped heads, or fall back to a different implementation entirely.
void RecordDecodeParameters(const MlDriftBuildContext& ctx, int splits,
                            int heads, int threads) {
  if (ctx.sdpa_stats == nullptr) return;
  ctx.sdpa_stats->Record(absl::StrCat("decode_splits_", splits));
  ctx.sdpa_stats->Record(absl::StrCat("decode_heads_", heads));
  ctx.sdpa_stats->Record(absl::StrCat("decode_threads_", threads));
}

bool SkipSdpaPrefill(const MlDriftBuildContext& ctx, absl::string_view reason) {
  RecordSdpaDecision(ctx, reason);
  return false;
}

// --- Tiled (Flash-Attention-2 style) GQA prefill SDPA ------------------------

struct FlashPrefillConfig {
  int threads = 128;
  int threads_per_row = 8;
  int key_block = 8;
  int q_per_thread = 1;

  int rows() const { return threads / threads_per_row; }
};

constexpr int kFlashLocalMemoryBudget = 32 * 1024;
constexpr int kFlashSuperTileTiles = 16;

bool LegacyPrefillSdpaRequested() {
  const char* env = std::getenv("LRT_SDPA_PREFILL");
  return env != nullptr && absl::string_view(env) == "legacy";
}

bool FlashSkipMaskedTilesEnabled() {
  const char* env = std::getenv("LRT_SDPA_FLASH_SKIP_MASK");
  return !(env != nullptr && absl::string_view(env) == "0");
}

FlashPrefillConfig GetFlashPrefillConfig() {
  FlashPrefillConfig config;
  const char* env = std::getenv("LRT_SDPA_FLASH_CFG");
  if (env == nullptr) return config;
  const std::vector<absl::string_view> parts = absl::StrSplit(env, 'x');
  int values[4] = {0, 0, 0, 1};
  if ((parts.size() != 3 && parts.size() != 4) ||
      !absl::SimpleAtoi(parts[0], &values[0]) ||
      !absl::SimpleAtoi(parts[1], &values[1]) ||
      !absl::SimpleAtoi(parts[2], &values[2]) ||
      (parts.size() == 4 && !absl::SimpleAtoi(parts[3], &values[3])) ||
      values[0] <= 0 || values[1] <= 0 || values[2] <= 0 || values[3] <= 0 ||
      values[3] > 4 || values[0] % values[1] != 0) {
    return config;
  }
  const int total_scores = values[2] * values[3];
  if (total_scores % values[1] != 0 && values[1] % total_scores != 0) {
    return config;
  }
  config.threads = values[0];
  config.threads_per_row = values[1];
  config.key_block = values[2];
  config.q_per_thread = values[3];
  return config;
}

// Returns the `__local` memory footprint of the flash prefill kernel in bytes,
// computed in 64-bit and saturated just above `kFlashLocalMemoryBudget` so
// out-of-range `LRT_SDPA_FLASH_CFG` or `d_slices` values can't overflow.
//
// With `ping_pong`, `v_tile` is double-buffered so the next tile's V can be
// stored before the current tile's `p * v` loop finishes without an
// end-of-loop barrier. With `wave_reduce` there are no intra-loop barriers
// either, so `k_tile` must also be double-buffered: otherwise a fast SIMD
// group could overwrite `k_tile` for `tile + 1` while a slower one is still
// reading it for `tile` (write-after-read race).
int FlashKvTileBuffers(bool ping_pong, bool wave_reduce) {
  if (!ping_pong) return 2;
  return wave_reduce ? 4 : 3;
}
int64_t FlashLocalMemoryBytes(const FlashPrefillConfig& config, int d_slices,
                              int kv_vec4_bytes, bool has_cache, bool ping_pong,
                              bool wave_reduce = false,
                              bool skip_masked_tiles = false) {
  const int64_t tile_vec4 = int64_t{config.key_block} * d_slices;
  const int64_t score_entries =
      int64_t{config.rows()} * config.q_per_thread * config.key_block;
  if (tile_vec4 > kFlashLocalMemoryBudget ||
      score_entries > kFlashLocalMemoryBudget) {
    return int64_t{kFlashLocalMemoryBudget} + 1;
  }
  int64_t bytes = tile_vec4 * kv_vec4_bytes * FlashKvTileBuffers(ping_pong,
                                                                  wave_reduce);
  if (!wave_reduce) {
    bytes += score_entries * config.threads_per_row * 4;
    bytes += score_entries * 4;
  }
  if (has_cache) {
    bytes += int64_t{wave_reduce ? (config.threads / 32) : config.threads} * 4;
  }
  if (skip_masked_tiles) {
    // Double-buffered `tile_active[2 * kFlashSuperTileTiles]`.
    bytes += int64_t{2 * kFlashSuperTileTiles} * 4;
  }
  return bytes;
}

// Appends the per-`q_tile` `cache_end` mask scan and workgroup max reduction
// shared by `GenerateFlashPrefillSdpaCode` and `TryAddFlash2PrefillSdpa`.
void AppendFlashCacheEndScan(std::string* c,
                             const ::ml_drift::GpuInfo& gpu_info, int threads,
                             bool wave_reduce,
                             absl::string_view mask_skip_thresh) {
  const std::string scan_loop = absl::StrCat(
      "  int last_visible = -1;\n",
      "  for (int sl = args.cache_slices - 1 - tid; sl >= 0; sl -= ", threads,
      ") {\n", "    for (int tm = q_t0; tm < q_t1; ++tm) {\n",
      "      float4 mv = ucl::Convert<float4>(args.mask.Read(tm, 0, sl));\n",
      "      if (mv.x >= ", mask_skip_thresh,
      ") last_visible = max(last_visible, sl * 4);\n",
      "      if (mv.y >= ", mask_skip_thresh,
      ") last_visible = max(last_visible, sl * 4 + 1);\n",
      "      if (mv.z >= ", mask_skip_thresh,
      ") last_visible = max(last_visible, sl * 4 + 2);\n",
      "      if (mv.w >= ", mask_skip_thresh,
      ") last_visible = max(last_visible, sl * 4 + 3);\n", "    }\n",
      "    if (last_visible >= 0) break;\n", "  }\n");
  if (wave_reduce) {
    const int num_sg = threads / 32;
    absl::StrAppend(c, "  __local int scan[", num_sg, "];\n", scan_loop,
                    "  int sg_max = ucl::WaveMax(last_visible);\n",
                    "  if ((tid & 31) == 0) {\n",
                    "    scan[tid >> 5] = sg_max;\n", "  }\n",
                    "  ucl::SyncThreads<WorkGroup, Local>();\n");
    if (gpu_info.IsApiWebGpu()) {
      absl::StrAppend(c, "  if (tid == 0) {\n", "    int ce_max = scan[0];\n");
      for (int s = 1; s < num_sg; ++s) {
        absl::StrAppend(c, "    ce_max = max(ce_max, scan[", s, "]);\n");
      }
      absl::StrAppend(c, "    scan[0] = ce_max;\n", "  }\n",
                      "  ucl::SyncThreads<WorkGroup, Local>();\n",
                      "  cache_end = workgroupUniformLoad(&scan[0]) + 1;\n");
    } else {
      absl::StrAppend(c, "  int ce_max = scan[0];\n");
      for (int s = 1; s < num_sg; ++s) {
        absl::StrAppend(c, "  ce_max = max(ce_max, scan[", s, "]);\n");
      }
      absl::StrAppend(c, "  cache_end = ce_max + 1;\n");
    }
  } else {
    absl::StrAppend(
        c, "  __local int scan[", threads, "];\n", scan_loop,
        "  scan[tid] = last_visible;\n",
        "  ucl::SyncThreads<WorkGroup, Local>();\n",
        "  for (int stride = ", threads / 2, "; stride > 0; stride /= 2) {\n",
        "    if (tid < stride) {\n",
        "      scan[tid] = max(scan[tid], scan[tid + stride]);\n", "    }\n",
        "    ucl::SyncThreads<WorkGroup, Local>();\n", "  }\n",
        "  cache_end = ",
        gpu_info.IsApiWebGpu() ? "workgroupUniformLoad(&scan[0])" : "scan[0]",
        " + 1;\n");
  }
}

std::string GenerateFlashPrefillSdpaCode(
    const ::ml_drift::GpuInfo& gpu_info, const FlashPrefillConfig& config,
    int d_slices, int gqa_ratio, int num_q_tiles, bool has_cache, bool has_gate,
    absl::string_view kv_type, bool ping_pong, bool wave_reduce,
    bool skip_masked_tiles, bool q_half_storage, int sliding_window = 0) {
  const int threads = config.threads;
  const int tpr = config.threads_per_row;
  const int kb = config.key_block;
  const int qpt = config.q_per_thread;
  const int rows = config.rows();
  const int spt = d_slices / tpr;
  const int base_block_q = rows / gqa_ratio;
  const int block_q = base_block_q * qpt;
  const int tile_vec4 = kb * d_slices;
  const int loads = tile_vec4 / threads;
  const std::string kv_zero =
      absl::StrCat("ucl::Convert<", kv_type, ">(ucl::Init<float4>(0.0f))");
  // Any additive mask value below `-8000.0f` (including QSA's `-9000.0f`,
  // FP16-clamped `-1e4f`, and `-65504.0f`) yields exact `0.0f` softmax weight
  // against any unmasked token (`exp(-8000) == 0`).
  const absl::string_view mask_skip_thresh =
      skip_masked_tiles ? "-8000.0f" : "-1e4f";
  const auto score_var = [&](int r, int j) {
    return qpt == 1 ? absl::StrCat("s", j) : absl::StrCat("s", r, "_", j);
  };
  const auto prob_var = [&](int r, int j) {
    return qpt == 1 ? absl::StrCat("p", j) : absl::StrCat("p", r, "_", j);
  };
  const auto q_var = [&](int r, int i) {
    return qpt == 1 ? absl::StrCat("q", i) : absl::StrCat("q", r, "_", i);
  };
  const auto o_var = [&](int r, int i) {
    return qpt == 1 ? absl::StrCat("o", i) : absl::StrCat("o", r, "_", i);
  };

  std::string c;
  if (wave_reduce) {
    absl::StrAppend(&c, "#pragma OPENCL EXTENSION ucl_wave_simd: enable\n");
  }
  if (gpu_info.IsApiOpenCl()) {
    absl::StrAppend(&c, "__attribute__((reqd_work_group_size(", threads,
                    ", 1, 1)))\n");
  }
  absl::StrAppend(
      &c, "MAIN_FUNCTION($0) {\n", "  int tid = ucl::GetLocalId<0>();\n",
      "  int group_x = ucl::GetGroupId<0>();\n",
      "  int q_tile = ", num_q_tiles - 1, " - group_x / args.q.Batch();\n",
      "  int B = group_x % args.q.Batch();\n",
      "  int h_kv = ucl::GetGroupId<1>();\n", "  args.q.SetBatchRef(B);\n",
      "  args.k.SetBatchRef(B);\n", "  args.v.SetBatchRef(B);\n",
      "  int mask_b = min(B, args.mask.Batch() - 1);\n",
      "  args.mask.SetBatchRef(mask_b);\n");
  if (has_cache) {
    absl::StrAppend(&c, "  args.k_cache.SetBatchRef(B);\n",
                    "  args.v_cache.SetBatchRef(B);\n");
  }
  absl::StrAppend(&c, "  int row = tid / ", tpr, ";\n", "  int part = tid % ",
                  tpr, ";\n", "  int q_t0 = q_tile * ", block_q, ";\n",
                  "  int q_t1 = min(args.seq_len, q_t0 + ", block_q, ");\n",
                  "  int h_q = h_kv * ", gqa_ratio, " + row % ", gqa_ratio,
                  ";\n");
  for (int r = 0; r < qpt; ++r) {
    absl::StrAppend(&c, "  int t", r, " = q_t0 + row / ", gqa_ratio, " + ",
                    r * base_block_q, ";\n", "  int t_rd", r, " = min(t", r,
                    ", args.seq_len - 1);\n");
  }
  const bool k_ping_pong = ping_pong && wave_reduce;
  absl::StrAppend(&c, "  __local ", kv_type, " k_tile[",
                  tile_vec4 * (k_ping_pong ? 2 : 1), "];\n", "  __local ",
                  kv_type, " v_tile[", tile_vec4 * (ping_pong ? 2 : 1),
                  "];\n");
  if (!wave_reduce) {
    absl::StrAppend(&c, "  __local float partials[", rows * qpt * kb * tpr,
                    "];\n", "  __local float scores[", rows * qpt * kb, "];\n");
  }
  if (skip_masked_tiles) {
    absl::StrAppend(&c, "  __local int tile_active[", 2 * kFlashSuperTileTiles,
                    "];\n");
  }
  for (int r = 0; r < qpt; ++r) {
    for (int i = 0; i < spt; ++i) {
      if (q_half_storage) {
        absl::StrAppend(&c, "  half4 ", q_var(r, i),
                        " = ucl::Convert<half4>(args.q.Read(t_rd", r,
                        ", h_q, part + ", i * tpr, "));\n");
      } else {
        absl::StrAppend(&c, "  float4 ", q_var(r, i),
                        " = ucl::Convert<float4>(args.q.Read(t_rd", r,
                        ", h_q, part + ", i * tpr, ")) * args.scale;\n");
      }
    }
    for (int i = 0; i < spt; ++i) {
      absl::StrAppend(&c, "  float4 ", o_var(r, i),
                      " = ucl::Init<float4>(0.0f);\n");
    }
    absl::StrAppend(&c, "  float m_i", r, " = -1e30f;\n  float l_i", r,
                    " = 0.0f;\n");
  }
  absl::StrAppend(&c, "  int cache_end = 0;\n");
  if (has_cache) {
    AppendFlashCacheEndScan(&c, gpu_info, threads, wave_reduce,
                            mask_skip_thresh);
  }
  absl::StrAppend(&c, "  int chunk_end = q_t1;\n",
                  "  int num_cache_tiles = (cache_end + ", kb - 1, ") / ", kb,
                  ";\n", "  int num_tiles = num_cache_tiles + (chunk_end + ",
                  kb - 1, ") / ", kb, ";\n");
  if (!has_cache && sliding_window > 0) {
    absl::StrAppend(&c, "  int first_tile = max(0, q_t0 - ", sliding_window - 1,
                    ") / ", kb, ";\n");
  } else {
    absl::StrAppend(&c, "  int first_tile = 0;\n");
  }

  const auto load_tile_to_regs = [&](absl::string_view tile_expr) {
    std::string s =
        absl::StrCat("    {\n", "      int tl = ", tile_expr, ";\n",
                     "      bool pf_cache = tl < num_cache_tiles;\n",
                     "      int pf_key0 = (tl - num_cache_tiles) * ", kb, ";\n",
                     "      if (pf_cache) { pf_key0 = tl * ", kb, "; }\n",
                     "      int pf_end = 0;\n", "      if (tl < num_tiles) {\n",
                     "        if (pf_cache) { pf_end = cache_end; } else { "
                     "pf_end = chunk_end; }\n",
                     "      }\n");
    for (int u = 0; u < loads; ++u) {
      absl::StrAppend(&s, "      {\n", "        int key = pf_key0 + (tid + ",
                      u * threads, ") / ", d_slices, ";\n",
                      "        int sl = (tid + ", u * threads, ") % ", d_slices,
                      ";\n", "        pk", u, " = ", kv_zero, ";\n",
                      "        pv", u, " = ", kv_zero, ";\n",
                      "        if (key < pf_end) {\n");
      const std::string chunk_read = absl::StrCat(
          "pk", u, " = ucl::Convert<", kv_type,
          ">(args.k.Read(key, h_kv, sl));\n", "            pv", u,
          " = ucl::Convert<", kv_type, ">(args.v.Read(key, h_kv, sl));\n");
      if (has_cache) {
        absl::StrAppend(&s, "          if (pf_cache) {\n", "            pk", u,
                        " = ucl::Convert<", kv_type,
                        ">(args.k_cache.Read(key, h_kv, sl));\n",
                        "            pv", u, " = ucl::Convert<", kv_type,
                        ">(args.v_cache.Read(key, h_kv, sl));\n",
                        "          } else {\n", "            ", chunk_read,
                        "          }\n");
      } else {
        absl::StrAppend(&s, "            ", chunk_read);
      }
      absl::StrAppend(&s, "        }\n", "      }\n");
    }
    absl::StrAppend(&s, "    }\n");
    return s;
  };

  if (skip_masked_tiles) {
    absl::StrAppend(
        &c, "  int active_idx = 0;\n", "  int super_idx = 0;\n",
        "  for (int super_base = first_tile; super_base < num_tiles; "
        "super_base += ",
        kFlashSuperTileTiles, ", ++super_idx) {\n",
        "    int sb = (super_idx & 1) * ", kFlashSuperTileTiles, ";\n",
        "    if (tid < ", kFlashSuperTileTiles, ") {\n",
        "      int tl = super_base + tid;\n", "      int act = 0;\n",
        "      if (tl < num_tiles) {\n",
        "        bool tl_cache = tl < num_cache_tiles;\n",
        "        int tl_key0 = (tl - num_cache_tiles) * ", kb, ";\n",
        "        int tl_end = chunk_end;\n",
        "        int tl_mcol0 = args.cache_len + tl_key0;\n",
        "        if (tl_cache) {\n", "          tl_key0 = tl * ", kb, ";\n",
        "          tl_end = cache_end;\n", "          tl_mcol0 = tl_key0;\n",
        "        }\n",
        "        for (int tm = q_t0; tm < q_t1 && act == 0; ++tm) {\n");
    for (int mq = 0; mq < kb / 4; ++mq) {
      absl::StrAppend(
          &c, "          if (tl_key0 + ", mq * 4, " < tl_end) {\n",
          "            float4 mv = ucl::Convert<float4>(args.mask.Read(tm, 0, "
          "(tl_mcol0 >> 2) + ",
          mq, "));\n", "            if ((mv.x >= -8000.0f) || (tl_key0 + ",
          mq * 4 + 1, " < tl_end && mv.y >= -8000.0f) || (tl_key0 + ",
          mq * 4 + 2, " < tl_end && mv.z >= -8000.0f) || (tl_key0 + ",
          mq * 4 + 3, " < tl_end && mv.w >= -8000.0f)) {\n",
          "              act = 1;\n", "            }\n", "          }\n");
    }
    absl::StrAppend(
        &c, "        }\n", "      }\n", "      tile_active[sb + tid] = act;\n",
        "    }\n", "    ucl::SyncThreads<WorkGroup, Local>();\n",
        "    for (int b = 0; b < ", kFlashSuperTileTiles, "; ++b) {\n",
        "      int tile = super_base + b;\n",
        "      if (tile >= num_tiles) break;\n", "      int is_active = ",
        gpu_info.IsApiWebGpu() ? "workgroupUniformLoad(&tile_active[sb + b])"
                               : "tile_active[sb + b]",
        ";\n", "      if (is_active == 0) continue;\n",
        "      bool in_cache = tile < num_cache_tiles;\n",
        "      int key0 = (tile - num_cache_tiles) * ", kb, ";\n",
        "      if (in_cache) { key0 = tile * ", kb, "; }\n",
        "      int key_end = chunk_end;\n",
        "      if (in_cache) { key_end = cache_end; }\n",
        "      int mask_col0 = args.cache_len + key0;\n",
        "      if (in_cache) { mask_col0 = key0; }\n", "      int vb = ",
        ping_pong ? absl::StrCat("(active_idx & 1) * ", tile_vec4) : "0", ";\n",
        "      int kvb = ", k_ping_pong ? "vb" : "0", ";\n",
        "      ++active_idx;\n");
    for (int u = 0; u < loads; ++u) {
      absl::StrAppend(&c, "      {\n", "        int key = key0 + (tid + ",
                      u * threads, ") / ", d_slices, ";\n",
                      "        int sl = (tid + ", u * threads, ") % ", d_slices,
                      ";\n", "        ", kv_type, " lk = ", kv_zero, ";\n",
                      "        ", kv_type, " lv = ", kv_zero, ";\n",
                      "        if (key < key_end) {\n");
      const std::string chunk_read = absl::StrCat(
          "lk = ucl::Convert<", kv_type, ">(args.k.Read(key, h_kv, sl));\n",
          "            lv = ucl::Convert<", kv_type,
          ">(args.v.Read(key, h_kv, sl));\n");
      if (has_cache) {
        absl::StrAppend(
            &c, "          if (in_cache) {\n", "            lk = ucl::Convert<",
            kv_type, ">(args.k_cache.Read(key, h_kv, sl));\n",
            "            lv = ucl::Convert<", kv_type,
            ">(args.v_cache.Read(key, h_kv, sl));\n", "          } else {\n",
            "            ", chunk_read, "          }\n");
      } else {
        absl::StrAppend(&c, "            ", chunk_read);
      }
      absl::StrAppend(&c, "        }\n", "        k_tile[kvb + tid + ",
                      u * threads, "] = lk;\n", "        v_tile[vb + tid + ",
                      u * threads, "] = lv;\n", "      }\n");
    }
    absl::StrAppend(&c, "      ucl::SyncThreads<WorkGroup, Local>();\n");
  } else {
    for (int u = 0; u < loads; ++u) {
      absl::StrAppend(&c, "  ", kv_type, " pk", u, ";\n  ", kv_type, " pv", u,
                      ";\n");
    }
    absl::StrAppend(&c, load_tile_to_regs("first_tile"));
    absl::StrAppend(
        &c, "  for (int tile = first_tile; tile < num_tiles; ++tile) {\n",
        "    bool in_cache = tile < num_cache_tiles;\n",
        "    int key0 = (tile - num_cache_tiles) * ", kb, ";\n",
        "    if (in_cache) { key0 = tile * ", kb, "; }\n",
        "    int key_end = chunk_end;\n",
        "    if (in_cache) { key_end = cache_end; }\n",
        "    int mask_col0 = args.cache_len + key0;\n",
        "    if (in_cache) { mask_col0 = key0; }\n", "    int vb = ",
        ping_pong ? absl::StrCat("(tile % 2) * ", tile_vec4) : "0", ";\n",
        "    int kvb = ", k_ping_pong ? "vb" : "0", ";\n");
    for (int u = 0; u < loads; ++u) {
      absl::StrAppend(&c, "    k_tile[kvb + tid + ", u * threads, "] = pk", u,
                      ";\n", "    v_tile[vb + tid + ", u * threads, "] = pv", u,
                      ";\n");
    }
    absl::StrAppend(&c, load_tile_to_regs("tile + 1"));
    absl::StrAppend(&c, "    ucl::SyncThreads<WorkGroup, Local>();\n");
  }

  for (int r = 0; r < qpt; ++r) {
    for (int j = 0; j < kb; ++j) {
      absl::StrAppend(&c, "    float ", score_var(r, j), " = 0.0f;\n");
    }
  }
  for (int j = 0; j < kb; ++j) {
    for (int i = 0; i < spt; ++i) {
      absl::StrAppend(&c, "    {\n",
                      "      float4 kv = ucl::Convert<float4>(k_tile[kvb + ",
                      j * d_slices + i * tpr, " + part]);\n");
      for (int r = 0; r < qpt; ++r) {
        if (q_half_storage) {
          absl::StrAppend(&c, "      ", score_var(r, j),
                          " += dot(ucl::Convert<float4>(", q_var(r, i),
                          "), kv);\n");
        } else {
          absl::StrAppend(&c, "      ", score_var(r, j), " += dot(",
                          q_var(r, i), ", kv);\n");
        }
      }
      absl::StrAppend(&c, "    }\n");
    }
  }

  if (wave_reduce) {
    static constexpr char kMaskComps[] = {'x', 'y', 'z', 'w'};
    for (int r = 0; r < qpt; ++r) {
      for (int mq = 0; mq < kb / 4; ++mq) {
        absl::StrAppend(&c, "    float4 mv", r, "_", mq,
                        " = ucl::Init<float4>(-1e30f);\n", "    if (key0 + ",
                        mq * 4, " < key_end) {\n", "      mv", r, "_", mq,
                        " = ucl::Convert<float4>(args.mask.Read(t_rd", r,
                        ", 0, (mask_col0 >> 2) + ", mq, "));\n", "    }\n");
      }
      for (int j = 0; j < kb; ++j) {
        const std::string sv = score_var(r, j);
        for (int delta = 1; delta < tpr; delta *= 2) {
          absl::StrAppend(&c, "    ", sv, " += ucl::WaveShuffleXor(", sv, ", ",
                          delta, "u);\n");
        }
        if (q_half_storage) {
          absl::StrAppend(&c, "    ", sv, " *= args.scale;\n");
        }
        const absl::string_view mcomp(&kMaskComps[j & 3], 1);
        absl::StrAppend(&c, "    {\n", "      float m_val = (key0 + ", j,
                        " < key_end) ? mv", r, "_", j / 4, ".", mcomp,
                        " : -1e30f;\n", "      ", sv,
                        " = (m_val >= ", mask_skip_thresh, ") ? (", sv,
                        " + m_val) : -1e30f;\n", "    }\n");
      }
    }
  } else {
    for (int r = 0; r < qpt; ++r) {
      for (int j = 0; j < kb; ++j) {
        absl::StrAppend(&c, "    partials[((row * ", qpt, " + ", r, ") * ", kb,
                        " + ", j, ") * ", tpr, " + part] = ", score_var(r, j),
                        ";\n");
      }
    }
    absl::StrAppend(&c, "    ucl::SyncThreads<WorkGroup, Local>();\n");

    const int total_scores = qpt * kb;
    const int score_iters = std::max(1, total_scores / tpr);
    for (int u = 0; u < score_iters; ++u) {
      if (tpr > total_scores) {
        absl::StrAppend(&c, "    if (part < ", total_scores, ") {\n");
      } else {
        absl::StrAppend(&c, "    {\n");
      }
      absl::StrAppend(&c, "      int sidx = part + ", u * tpr, ";\n",
                      "      int sr = sidx / ", kb, ";\n",
                      "      int j = sidx % ", kb, ";\n",
                      "      int pbase = (row * ", total_scores, " + sidx) * ",
                      tpr, ";\n", "      float s =");
      for (int p = 0; p < tpr; ++p) {
        absl::StrAppend(&c, p == 0 ? " " : " + ", "partials[pbase + ", p, "]");
      }
      absl::StrAppend(&c, ";\n");
      if (q_half_storage) {
        absl::StrAppend(&c, "      s *= args.scale;\n");
      }
      absl::StrAppend(&c, "      int t_m = min(q_t0 + row / ", gqa_ratio,
                      " + sr * ", base_block_q, ", args.seq_len - 1);\n",
                      R"(      float m_val = -1e30f;
      if (key0 + j < key_end) {
        int col = mask_col0 + j;
        float4 mv = ucl::Convert<float4>(args.mask.Read(t_m, 0, col / 4));
        int comp = col % 4;
        m_val = mv.w;
        if (comp == 0) {
          m_val = mv.x;
        } else if (comp == 1) {
          m_val = mv.y;
        } else if (comp == 2) {
          m_val = mv.z;
        }
      }
      float score_val = -1e30f;
      if (m_val >= )",
                      mask_skip_thresh, R"() {
        score_val = s + m_val;
      }
      scores[row * )",
                      total_scores, R"( + sidx] = score_val;
    }
)");
    }
    absl::StrAppend(&c, "    ucl::SyncThreads<WorkGroup, Local>();\n");

    for (int r = 0; r < qpt; ++r) {
      for (int j = 0; j < kb; ++j) {
        absl::StrAppend(&c, "    ", score_var(r, j), " = scores[(row * ", qpt,
                        " + ", r, ") * ", kb, " + ", j, "];\n");
      }
    }
  }

  for (int r = 0; r < qpt; ++r) {
    absl::StrAppend(&c, "    float m_tile", r, " = ", score_var(r, 0), ";\n");
    for (int j = 1; j < kb; ++j) {
      absl::StrAppend(&c, "    m_tile", r, " = max(m_tile", r, ", ",
                      score_var(r, j), ");\n");
    }
    absl::StrAppend(&c, "    float m_new", r, " = max(m_i", r, ", m_tile", r,
                    ");\n", "    float alpha", r, " = exp2((m_i", r, " - m_new",
                    r, ") * 1.44269504f);\n");
    for (int j = 0; j < kb; ++j) {
      absl::StrAppend(&c, "    float ", prob_var(r, j), " = 0.0f;\n",
                      "    if (", score_var(r, j), " > -1e29f) { ",
                      prob_var(r, j), " = exp2((", score_var(r, j), " - m_new",
                      r, ") * 1.44269504f); }\n");
    }
    absl::StrAppend(&c, "    l_i", r, " = l_i", r, " * alpha", r);
    for (int j = 0; j < kb; ++j) {
      absl::StrAppend(&c, " + ", prob_var(r, j));
    }
    absl::StrAppend(&c, ";\n    m_i", r, " = m_new", r, ";\n");
    for (int i = 0; i < spt; ++i) {
      absl::StrAppend(&c, "    ", o_var(r, i), " = ", o_var(r, i), " * alpha",
                      r, ";\n");
    }
  }
  for (int j = 0; j < kb; ++j) {
    for (int i = 0; i < spt; ++i) {
      absl::StrAppend(&c, "    {\n",
                      "      float4 vv = ucl::Convert<float4>(v_tile[vb + ",
                      j * d_slices + i * tpr, " + part]);\n");
      for (int r = 0; r < qpt; ++r) {
        absl::StrAppend(&c, "      ", o_var(r, i), " += ", prob_var(r, j),
                        " * vv;\n");
      }
      absl::StrAppend(&c, "    }\n");
    }
  }
  if (!ping_pong) {
    absl::StrAppend(&c, "    ucl::SyncThreads<WorkGroup, Local>();\n");
  }
  if (skip_masked_tiles) {
    absl::StrAppend(&c, "    }\n  }\n");
  } else {
    absl::StrAppend(&c, "  }\n");
  }

  for (int r = 0; r < qpt; ++r) {
    absl::StrAppend(&c, "  if (t", r, " < args.seq_len) {\n",
                    "    float inv_l = 0.0f;\n", "    if (l_i", r,
                    " > 0.0f) { inv_l = 1.0f / l_i", r, "; }\n",
                    "    int out_base = h_q * ", d_slices, " + part;\n");
    for (int i = 0; i < spt; ++i) {
      absl::StrAppend(&c, "    float4 r", i, " = ", o_var(r, i), " * inv_l;\n");
      if (has_gate) {
        absl::StrAppend(
            &c, "    r", i, " = r", i,
            " / (ucl::Init<float4>(1.0f) + exp(-ucl::Convert<float4>("
            "args.gate.Read(t",
            r, ", B, out_base + ", i * tpr, "))));\n");
      }
      absl::StrAppend(&c,
                      "    { args.out::type lrt_wv = "
                      "ucl::Convert<args.out::type>(r",
                      i, "); args.out.Write(lrt_wv, t", r, ", B, out_base + ",
                      i * tpr, "); }\n");
    }
    absl::StrAppend(&c, "  }\n");
  }
  absl::StrAppend(&c, "}\n");
  return c;
}

bool TryAddFlash2PrefillSdpa(
    MlDriftBuildContext& ctx, const GqaSdpaGateOperation& data,
    const MlDriftTensorHandle& q, const MlDriftTensorHandle& k,
    const MlDriftTensorHandle& v, const MlDriftTensorHandle& k_cache,
    const MlDriftTensorHandle& v_cache, const MlDriftTensorHandle& mask,
    const MlDriftTensorHandle& gate, const MlDriftTensorHandle& out, int batch,
    int seq_len, int cache_len, int d_slices, int gqa_ratio, bool kv_fp16,
    int64_t local_mem_budget, bool allow_wave_reduce) {
  if (std::getenv("LRT_SDPA_FLASH_CFG") != nullptr) return false;
  const char* flash2_env = std::getenv("LRT_SDPA_FLASH2");
  if (flash2_env != nullptr && absl::string_view(flash2_env) == "0") {
    return false;
  }
  const bool force_flash2 =
      flash2_env != nullptr && absl::string_view(flash2_env) == "1";
  // Prefer the 2D outer-product FlashAttention-2 kernel (`BR=32, BC=32`,
  // `K_CHUNK=16` vec4 slices = 64 dims) on non-subgroup GPUs (e.g. NVIDIA
  // OpenCL) where avoiding `partials[]` reductions and streaming 64-dim chunks
  // fits even full FP32 `head_dim=256` inside 22.1 KiB local memory (`<= 32`
  // KiB) while raising `S = Q*K^T` and `O += P*V` to `4x2` outer products.
  if (allow_wave_reduce && !force_flash2) return false;
  constexpr int kThreads = 128;
  constexpr int kBr = 32;
  constexpr int kBc = 32;
  constexpr int kChunkSlices = 16;
  const ::ml_drift::GpuInfo& gpu_info = ctx.gpu_model_builder->gpu_info();
  if (seq_len < 16 || d_slices < kChunkSlices || d_slices > 64 ||
      d_slices % kChunkSlices != 0 || kBr % gqa_ratio != 0 ||
      (data.has_cache && cache_len % 4 != 0) ||
      !::ml_drift::IsValidWorkgroup(gpu_info,
                                    ::ml_drift::int3(kThreads, 1, 1))) {
    return false;
  }
  const int q_stride = kChunkSlices + 1;
  const int q_buf_elems = kBr * q_stride;
  const int smem_elems = (kBr + kBc) * q_stride;  // 1088 vec4s
  const int v_keys = (d_slices <= 32) ? kBc : (kBc / 2);
  const int v_stride = d_slices + 1;
  const int s_stride = kBc + 1;
  const bool use_half_smem =
      kv_fp16 &&
      q.tensor_desc.GetDataType() == ::ml_drift::DataType::kFloat16 &&
      gpu_info.SupportsFP16();
  const int kv_vec4_bytes = use_half_smem ? 8 : 16;
  const bool skip_masked_tiles =
      FlashSkipMaskedTilesEnabled() && (data.has_cache || seq_len >= 256);
  const int64_t local_bytes =
      int64_t{smem_elems} * kv_vec4_bytes + int64_t{kBr} * s_stride * 4 +
      int64_t{3 * kBr} * 4 + (data.has_cache ? int64_t{kThreads} * 4 : 0) +
      (skip_masked_tiles ? int64_t{2 * kFlashSuperTileTiles} * 4 : 0);
  if (local_bytes > local_mem_budget) return false;

  const int block_q = kBr / gqa_ratio;
  const int64_t num_q_tiles_64 = (int64_t{seq_len} + block_q - 1) / block_q;
  if (num_q_tiles_64 > std::numeric_limits<int>::max() ||
      !CheckGridProductFitsInt("GqaSdpaGate", "flash2_prefill x", kThreads,
                               num_q_tiles_64, batch)
           .ok()) {
    return false;
  }
  const int num_q_tiles = static_cast<int>(num_q_tiles_64);
  const int spt = d_slices / kChunkSlices;
  const int loads_chunk = (kBr * kChunkSlices) / kThreads;  // 4 loads/thread
  const int loads_v_half = (v_keys * d_slices) / kThreads;  // 4..8 loads/thread
  const absl::string_view kv_type = use_half_smem ? "half4" : "float4";
  const std::string kv_zero =
      absl::StrCat("ucl::Convert<", kv_type, ">(ucl::Init<float4>(0.0f))");
  const absl::string_view mask_skip_thresh =
      skip_masked_tiles ? "-8000.0f" : "-1e4f";

  std::string c;
  if (gpu_info.IsApiOpenCl()) {
    absl::StrAppend(&c, "__attribute__((reqd_work_group_size(", kThreads,
                    ", 1, 1)))\n");
  }
  absl::StrAppend(
      &c, "MAIN_FUNCTION($0) {\n", "  int tid = ucl::GetLocalId<0>();\n",
      "  int group_x = ucl::GetGroupId<0>();\n",
      "  int q_tile = ", num_q_tiles - 1, " - group_x / args.q.Batch();\n",
      "  int B = group_x % args.q.Batch();\n",
      "  int h_kv = ucl::GetGroupId<1>();\n", "  args.q.SetBatchRef(B);\n",
      "  args.k.SetBatchRef(B);\n", "  args.v.SetBatchRef(B);\n",
      "  int mask_b = min(B, args.mask.Batch() - 1);\n",
      "  args.mask.SetBatchRef(mask_b);\n");
  if (data.has_cache) {
    absl::StrAppend(&c, "  args.k_cache.SetBatchRef(B);\n",
                    "  args.v_cache.SetBatchRef(B);\n");
  }
  // Unified local tile buffer (`smem[1088]`):
  // - During `S = Q*K^T`: `Q` in `[0, 544)`, `K` in `[544, 1088)`.
  // - During `O += P*V`: `v_keys` keys x full `d_slices` (`<= 16*65 = 1040` or
  //   `32*33 = 1056 <= 1088`) so each `P` load feeds a `4 x spt` outer product.
  absl::StrAppend(&c, "  int q_t0 = q_tile * ", block_q, ";\n",
                  "  int q_t1 = min(args.seq_len, q_t0 + ", block_q, ");\n",
                  "  __local ", kv_type, " smem[", smem_elems, "];\n",
                  "  __local float s_tile[", kBr * s_stride, "];\n",
                  "  __local float m_sh[", kBr, "];\n", "  __local float l_sh[",
                  kBr, "];\n", "  __local float alpha_sh[", kBr, "];\n");
  if (skip_masked_tiles) {
    absl::StrAppend(&c, "  __local int tile_active[", 2 * kFlashSuperTileTiles,
                    "];\n");
  }
  absl::StrAppend(&c, "  if (tid < ", kBr, ") {\n", "    m_sh[tid] = -1e30f;\n",
                  "    l_sh[tid] = 0.0f;\n", "  }\n");
  for (int rr = 0; rr < 4; ++rr) {
    for (int s = 0; s < spt; ++s) {
      absl::StrAppend(&c, "  float4 o", rr, "_", s,
                      " = ucl::Init<float4>(0.0f);\n");
    }
  }

  absl::StrAppend(&c, "  int cache_end = 0;\n");
  if (data.has_cache) {
    AppendFlashCacheEndScan(&c, gpu_info, kThreads, /*wave_reduce=*/false,
                            mask_skip_thresh);
  } else {
    absl::StrAppend(&c, "  ucl::SyncThreads<WorkGroup, Local>();\n");
  }

  absl::StrAppend(&c, "  int chunk_end = q_t1;\n",
                  "  int num_cache_tiles = (cache_end + ", kBc - 1, ") / ", kBc,
                  ";\n",
                  "  int num_tiles = num_cache_tiles + (chunk_end "
                  "+ ",
                  kBc - 1, ") / ", kBc, ";\n");
  if (!data.has_cache && data.sliding_window > 0) {
    absl::StrAppend(&c, "  int first_tile = max(0, q_t0 - ",
                    data.sliding_window - 1, ") / ", kBc, ";\n");
  } else {
    absl::StrAppend(&c, "  int first_tile = 0;\n");
  }
  // Thread mappings:
  // - `S = Q*K^T`: 8 row groups (`mr = tid / 16`, 4 rows) x 16 col groups
  //   (`md = tid % 16`, 2 keys) -> 4x2 outer product (`8` floats/thread).
  // - `O += P*V`: 8 row groups (`mr = tid / 16`, 4 rows) x 16 slice lanes
  //   (`md = tid % 16`, `spt` slices) -> 4 x `spt` (`spt = 1..4`) `float4`
  //   outer product.
  absl::StrAppend(
      &c, "  int mr = tid / 16;\n", "  int md = tid % 16;\n",
      "  int qb0 = (4 * mr) * ", q_stride, ";\n", "  int qb1 = (4 * mr + 1) * ",
      q_stride, ";\n", "  int qb2 = (4 * mr + 2) * ", q_stride, ";\n",
      "  int qb3 = (4 * mr + 3) * ", q_stride, ";\n",
      "  int kb0 = ", q_buf_elems, " + (2 * md) * ", q_stride, ";\n",
      "  int kb1 = ", q_buf_elems, " + (2 * md + 1) * ", q_stride, ";\n");

  const auto emit_load_v_half = [&](int key_offset) {
    for (int u = 0; u < loads_v_half; ++u) {
      absl::StrAppend(&c, "      {\n", "        int idx = tid + ", u * kThreads,
                      ";\n", "        int j = idx / ", d_slices, ";\n",
                      "        int sl = idx % ", d_slices, ";\n",
                      "        int key = key0 + ", key_offset, " + j;\n",
                      "        ", kv_type, " lv = ", kv_zero, ";\n",
                      "        if (key < key_end) {\n");
      if (data.has_cache) {
        absl::StrAppend(
            &c, "          if (in_cache) {\n", "            lv = ucl::Convert<",
            kv_type, ">(args.v_cache.Read(key, h_kv, sl));\n",
            "          } else {\n", "            lv = ucl::Convert<", kv_type,
            ">(args.v.Read(key, h_kv, sl));\n", "          }\n");
      } else {
        absl::StrAppend(&c, "          lv = ucl::Convert<", kv_type,
                        ">(args.v.Read(key, h_kv, sl));\n");
      }
      absl::StrAppend(&c, "        }\n", "        smem[j * ", v_stride,
                      " + sl] = lv;\n", "      }\n");
    }
  };

  if (skip_masked_tiles) {
    absl::StrAppend(
        &c, "  int super_idx = 0;\n",
        "  for (int super_base = first_tile; super_base < num_tiles; "
        "super_base += ",
        kFlashSuperTileTiles, ", ++super_idx) {\n",
        "    int sb = (super_idx & 1) * ", kFlashSuperTileTiles, ";\n",
        "    if (tid < ", kFlashSuperTileTiles, ") {\n",
        "      int tl = super_base + tid;\n", "      int act = 0;\n",
        "      if (tl < num_tiles) {\n",
        "        bool tl_cache = tl < num_cache_tiles;\n",
        "        int tl_key0 = (tl - num_cache_tiles) * ", kBc, ";\n",
        "        int tl_end = chunk_end;\n",
        "        int tl_mcol0 = args.cache_len + tl_key0;\n",
        "        if (tl_cache) {\n", "          tl_key0 = tl * ", kBc, ";\n",
        "          tl_end = cache_end;\n", "          tl_mcol0 = tl_key0;\n",
        "        }\n",
        "        for (int tm = q_t0; tm < q_t1 && act == 0; ++tm) {\n",
        "          for (int mq = 0; mq < ", kBc / 4, " && act == 0; ++mq) {\n",
        "            if (tl_key0 + mq * 4 < tl_end) {\n",
        "              float4 mv = ucl::Convert<float4>(args.mask.Read(tm, 0, "
        "(tl_mcol0 >> 2) + mq));\n",
        "              if ((mv.x >= ", mask_skip_thresh,
        ") || (tl_key0 + mq * 4 + 1 < tl_end && mv.y >= ", mask_skip_thresh,
        ") || (tl_key0 + mq * 4 + 2 < tl_end && mv.z >= ", mask_skip_thresh,
        ") || (tl_key0 + mq * 4 + 3 < tl_end && mv.w >= ", mask_skip_thresh,
        ")) {\n", "                act = 1;\n", "              }\n",
        "            }\n", "          }\n", "        }\n", "      }\n",
        "      tile_active[sb + tid] = act;\n", "    }\n",
        "    ucl::SyncThreads<WorkGroup, Local>();\n",
        "    for (int b = 0; b < ", kFlashSuperTileTiles, "; ++b) {\n",
        "      int tile = super_base + b;\n",
        "      if (tile >= num_tiles) break;\n", "      int is_active = ",
        gpu_info.IsApiWebGpu() ? "workgroupUniformLoad(&tile_active[sb + b])"
                               : "tile_active[sb + b]",
        ";\n", "      if (is_active == 0) continue;\n");
  } else {
    absl::StrAppend(&c,
                    "  for (int tile = first_tile; tile < num_tiles; "
                    "++tile) {\n");
  }

  absl::StrAppend(&c, "      bool in_cache = tile < num_cache_tiles;\n",
                  "      int key0 = (tile - num_cache_tiles) * ", kBc, ";\n",
                  "      if (in_cache) { key0 = tile * ", kBc, "; }\n",
                  "      int key_end = chunk_end;\n",
                  "      if (in_cache) { key_end = cache_end; }\n",
                  "      int mask_col0 = args.cache_len + key0;\n",
                  "      if (in_cache) { mask_col0 = key0; }\n");

  // 1. Stream Q and K in 16-vec4 (64-dim) chunks into smem[0..543] /
  //    [544..1087] and accumulate S[32, 32] with a 4x2 outer-product tile.
  absl::StrAppend(&c, "      float s00 = 0.0f; float s01 = 0.0f;\n",
                  "      float s10 = 0.0f; float s11 = 0.0f;\n",
                  "      float s20 = 0.0f; float s21 = 0.0f;\n",
                  "      float s30 = 0.0f; float s31 = 0.0f;\n",
                  "      for (int dc = 0; dc < ", d_slices,
                  "; dc += ", kChunkSlices, ") {\n",
                  "        if (dc > 0) { ucl::SyncThreads<WorkGroup, Local>(); "
                  "}\n");
  for (int u = 0; u < loads_chunk; ++u) {
    absl::StrAppend(
        &c, "        {\n", "          int idx = tid + ", u * kThreads, ";\n",
        "          int r = idx / ", kChunkSlices, ";\n",
        "          int sl = idx % ", kChunkSlices, ";\n",
        "          int t_r = min(q_t0 + r / ", gqa_ratio,
        ", args.seq_len - 1);\n", "          int h_q = h_kv * ", gqa_ratio,
        " + r % ", gqa_ratio, ";\n", "          smem[r * ", q_stride,
        " + sl] = ucl::Convert<", kv_type,
        ">(args.q.Read(t_r, h_q, dc + sl));\n",
        "          int key = key0 + r;\n", "          ", kv_type,
        " lk = ", kv_zero, ";\n", "          if (key < key_end) {\n");
    if (data.has_cache) {
      absl::StrAppend(
          &c, "            if (in_cache) {\n",
          "              lk = ucl::Convert<", kv_type,
          ">(args.k_cache.Read(key, h_kv, dc + sl));\n",
          "            } else {\n", "              lk = ucl::Convert<", kv_type,
          ">(args.k.Read(key, h_kv, dc + sl));\n", "            }\n");
    } else {
      absl::StrAppend(&c, "            lk = ucl::Convert<", kv_type,
                      ">(args.k.Read(key, h_kv, dc + sl));\n");
    }
    absl::StrAppend(&c, "          }\n", "          smem[", q_buf_elems,
                    " + r * ", q_stride, " + sl] = lk;\n", "        }\n");
  }
  absl::StrAppend(&c, "        ucl::SyncThreads<WorkGroup, Local>();\n",
                  "        for (int sl = 0; sl < ", kChunkSlices,
                  "; sl += 4) {\n");
  for (int u = 0; u < 4; ++u) {
    absl::StrAppend(
        &c, "          {\n",
        "            float4 q0 = ucl::Convert<float4>(smem[qb0 + sl + ", u,
        "]);\n",
        "            float4 q1 = ucl::Convert<float4>(smem[qb1 + sl + ", u,
        "]);\n",
        "            float4 q2 = ucl::Convert<float4>(smem[qb2 + sl + ", u,
        "]);\n",
        "            float4 q3 = ucl::Convert<float4>(smem[qb3 + sl + ", u,
        "]);\n",
        "            float4 k0 = ucl::Convert<float4>(smem[kb0 + sl + ", u,
        "]);\n",
        "            float4 k1 = ucl::Convert<float4>(smem[kb1 + sl + ", u,
        "]);\n", "            s00 += dot(q0, k0); s01 += dot(q0, k1);\n",
        "            s10 += dot(q1, k0); s11 += dot(q1, k1);\n",
        "            s20 += dot(q2, k0); s21 += dot(q2, k1);\n",
        "            s30 += dot(q3, k0); s31 += dot(q3, k1);\n",
        "          }\n");
  }
  absl::StrAppend(
      &c, "        }\n", "      }\n", "      s_tile[(4 * mr) * ", s_stride,
      " + 2 * md] = s00 * args.scale;\n", "      s_tile[(4 * mr) * ", s_stride,
      " + 2 * md + 1] = s01 * args.scale;\n", "      s_tile[(4 * mr + 1) * ",
      s_stride, " + 2 * md] = s10 * args.scale;\n",
      "      s_tile[(4 * mr + 1) * ", s_stride,
      " + 2 * md + 1] = s11 * args.scale;\n", "      s_tile[(4 * mr + 2) * ",
      s_stride, " + 2 * md] = s20 * args.scale;\n",
      "      s_tile[(4 * mr + 2) * ", s_stride,
      " + 2 * md + 1] = s21 * args.scale;\n", "      s_tile[(4 * mr + 3) * ",
      s_stride, " + 2 * md] = s30 * args.scale;\n",
      "      s_tile[(4 * mr + 3) * ", s_stride,
      " + 2 * md + 1] = s31 * args.scale;\n",
      "      ucl::SyncThreads<WorkGroup, Local>();\n");

  // 2. Fused: load first `v_keys` of V across full `d_slices` into `smem`
  //    while warp 0 (`tid < 32`) runs in-place exact masked online softmax on
  //    `s_tile` (zero private `sv[]` array spill).
  emit_load_v_half(/*key_offset=*/0);
  absl::StrAppend(
      &c, "      if (tid < ", kBr, ") {\n",
      "        int t_m = min(q_t0 + tid / ", gqa_ratio,
      ", args.seq_len - 1);\n", "        int sbase = tid * ", s_stride, ";\n",
      "        float m_tile = -1e30f;\n", "        for (int mq = 0; mq < ",
      kBc / 4, "; ++mq) {\n",
      "          float4 mv = ucl::Init<float4>(-1e30f);\n",
      "          if (key0 + mq * 4 < key_end) {\n",
      "            mv = ucl::Convert<float4>(args.mask.Read(t_m, 0, "
      "(mask_col0 >> 2) + mq));\n",
      "          }\n", "          int j0 = mq * 4;\n",
      "          float sc0 = -1e30f;\n",
      "          if (key0 + j0 < key_end && mv.x >= ", mask_skip_thresh,
      ") { sc0 = s_tile[sbase + j0] + mv.x; }\n",
      "          s_tile[sbase + j0] = sc0; m_tile = max(m_tile, sc0);\n",
      "          float sc1 = -1e30f;\n",
      "          if (key0 + j0 + 1 < key_end && mv.y >= ", mask_skip_thresh,
      ") { sc1 = s_tile[sbase + j0 + 1] + mv.y; }\n",
      "          s_tile[sbase + j0 + 1] = sc1; m_tile = max(m_tile, sc1);\n",
      "          float sc2 = -1e30f;\n",
      "          if (key0 + j0 + 2 < key_end && mv.z >= ", mask_skip_thresh,
      ") { sc2 = s_tile[sbase + j0 + 2] + mv.z; }\n",
      "          s_tile[sbase + j0 + 2] = sc2; m_tile = max(m_tile, sc2);\n",
      "          float sc3 = -1e30f;\n",
      "          if (key0 + j0 + 3 < key_end && mv.w >= ", mask_skip_thresh,
      ") { sc3 = s_tile[sbase + j0 + 3] + mv.w; }\n",
      "          s_tile[sbase + j0 + 3] = sc3; m_tile = max(m_tile, sc3);\n",
      "        }\n", "        float m_old = m_sh[tid];\n",
      "        float m_new = max(m_old, m_tile);\n",
      "        float alpha = exp2((m_old - m_new) * 1.44269504f);\n",
      "        float l_sum = l_sh[tid] * alpha;\n",
      "        for (int j = 0; j < ", kBc, "; ++j) {\n",
      "          float scv = s_tile[sbase + j];\n",
      "          float pv = 0.0f;\n",
      "          if (scv > -1e29f) { pv = exp2((scv - m_new) * "
      "1.44269504f); }\n",
      "          s_tile[sbase + j] = pv;\n", "          l_sum += pv;\n",
      "        }\n", "        m_sh[tid] = m_new;\n",
      "        l_sh[tid] = l_sum;\n", "        alpha_sh[tid] = alpha;\n",
      "      }\n", "      ucl::SyncThreads<WorkGroup, Local>();\n");

  // 3. Rescale O and accumulate P * V with full-D `4 x spt` outer products
  //    (halving `s_tile` LDS reads and doubling FMA intensity per `p` load).
  for (int rr = 0; rr < 4; ++rr) {
    absl::StrAppend(&c, "      {\n", "        float a = alpha_sh[4 * mr + ", rr,
                    "];\n");
    for (int s = 0; s < spt; ++s) {
      absl::StrAppend(&c, "        o", rr, "_", s, " *= a;\n");
    }
    absl::StrAppend(&c, "      }\n");
  }
  for (int key_off = 0; key_off < kBc; key_off += v_keys) {
    if (key_off > 0) {
      absl::StrAppend(&c, "      ucl::SyncThreads<WorkGroup, Local>();\n");
      emit_load_v_half(key_off);
      absl::StrAppend(&c, "      ucl::SyncThreads<WorkGroup, Local>();\n");
    }
    absl::StrAppend(&c, "      for (int j = 0; j < ", v_keys, "; j += 2) {\n");
    for (int u = 0; u < 2; ++u) {
      absl::StrAppend(&c, "        {\n");
      for (int rr = 0; rr < 4; ++rr) {
        absl::StrAppend(&c, "          float p", rr, " = s_tile[(4 * mr + ", rr,
                        ") * ", s_stride, " + ", key_off, " + j + ", u, "];\n");
      }
      for (int s = 0; s < spt; ++s) {
        absl::StrAppend(&c, "          float4 vv", s,
                        " = ucl::Convert<float4>(smem[(j + ", u, ") * ",
                        v_stride, " + md + ", s * kChunkSlices, "]);\n");
      }
      for (int s = 0; s < spt; ++s) {
        for (int rr = 0; rr < 4; ++rr) {
          absl::StrAppend(&c, "          o", rr, "_", s, " += p", rr, " * vv",
                          s, ";\n");
        }
      }
      absl::StrAppend(&c, "        }\n");
    }
    absl::StrAppend(&c, "      }\n");
  }
  absl::StrAppend(&c, "      ucl::SyncThreads<WorkGroup, Local>();\n");
  if (skip_masked_tiles) {
    absl::StrAppend(&c, "    }\n  }\n");
  } else {
    absl::StrAppend(&c, "  }\n");
  }

  // Epilogue: normalize by l_sh, apply optional sigmoid gate, write out.
  for (int rr = 0; rr < 4; ++rr) {
    absl::StrAppend(
        &c, "  {\n", "    int r = 4 * mr + ", rr, ";\n",
        "    int t = q_t0 + r / ", gqa_ratio, ";\n", "    int h_q = h_kv * ",
        gqa_ratio, " + r % ", gqa_ratio, ";\n", "    if (t < args.seq_len) {\n",
        "      float l_val = l_sh[r];\n", "      float inv_l = 0.0f;\n",
        "      if (l_val > 0.0f) { inv_l = 1.0f / l_val; }\n",
        "      int out_base = h_q * ", d_slices, " + md;\n");
    for (int s = 0; s < spt; ++s) {
      absl::StrAppend(&c, "      float4 rv", s, " = o", rr, "_", s,
                      " * inv_l;\n");
      if (data.has_gate) {
        absl::StrAppend(
            &c, "      rv", s, " = rv", s,
            " / (ucl::Init<float4>(1.0f) + "
            "exp(-ucl::Convert<float4>(args.gate.Read(t, B, out_base + ",
            s * kChunkSlices, "))));\n");
      }
      absl::StrAppend(&c,
                      "      { args.out::type lrt_wv = "
                      "ucl::Convert<args.out::type>(rv",
                      s, "); args.out.Write(lrt_wv, t, B, out_base + ",
                      s * kChunkSlices, "); }\n");
    }
    absl::StrAppend(&c, "    }\n  }\n");
  }
  absl::StrAppend(&c, "}\n");

  auto op = std::make_unique<FixedWorkgroupOp>(
      ::ml_drift::int3(kThreads * num_q_tiles * batch, data.num_kv_heads, 1),
      ::ml_drift::int3(kThreads, 1, 1));
  std::vector<MlDriftTensorHandle> srcs = {q, k, v};
  op->AddSrcTensor("q", q.tensor_desc);
  op->AddSrcTensor("k", k.tensor_desc);
  op->AddSrcTensor("v", v.tensor_desc);
  if (data.has_cache) {
    op->AddSrcTensor("k_cache", k_cache.tensor_desc);
    op->AddSrcTensor("v_cache", v_cache.tensor_desc);
    srcs.push_back(k_cache);
    srcs.push_back(v_cache);
  }
  op->AddSrcTensor("mask", mask.tensor_desc);
  srcs.push_back(mask);
  if (data.has_gate) {
    op->AddSrcTensor("gate", gate.tensor_desc);
    srcs.push_back(gate);
  }
  op->AddDstTensor("out", out.tensor_desc);
  op->args_.AddInt("seq_len", seq_len);
  op->args_.AddInt("cache_len", cache_len);
  if (data.has_cache) {
    op->args_.AddInt("cache_slices", cache_len / 4);
  }
  op->args_.AddFloat("scale", data.scale);
  op->code_ = std::move(c);
  ctx.gpu_model_builder->AddGpuOperation(srcs, {out}, std::move(op),
                                         "gqa_sdpa_flash_prefill");
  return true;
}

bool TryAddFlashPrefillSdpa(
    MlDriftBuildContext& ctx, const GqaSdpaGateOperation& data,
    const MlDriftTensorHandle& q, const MlDriftTensorHandle& k,
    const MlDriftTensorHandle& v, const MlDriftTensorHandle& k_cache,
    const MlDriftTensorHandle& v_cache, const MlDriftTensorHandle& mask,
    const MlDriftTensorHandle& gate, const MlDriftTensorHandle& out, int batch,
    int seq_len, int cache_len, int d_slices) {
  const ::ml_drift::GpuInfo& gpu_info = ctx.gpu_model_builder->gpu_info();
  FlashPrefillConfig config = GetFlashPrefillConfig();
  if (seq_len <= 1) return false;
  if (LegacyPrefillSdpaRequested()) {
    return SkipSdpaPrefill(ctx, "flash_skip_override");
  }
  if (data.num_kv_heads <= 0 || data.num_heads % data.num_kv_heads != 0) {
    return SkipSdpaPrefill(ctx, "flash_skip_heads");
  }
  // The tiles index the current K and V over `[0, seq_len)` tokens.
  const ::ml_drift::BHWC kv_shape(batch, data.num_kv_heads, seq_len,
                                  d_slices * 4);
  if (k.tensor_desc.GetBHWCShape() != kv_shape ||
      v.tensor_desc.GetBHWCShape() != kv_shape) {
    return SkipSdpaPrefill(ctx, "flash_skip_kv_shape");
  }
  const int gqa_ratio = data.num_heads / data.num_kv_heads;
  bool kv_fp16 =
      k.tensor_desc.GetDataType() == ::ml_drift::DataType::kFloat16 &&
      v.tensor_desc.GetDataType() == ::ml_drift::DataType::kFloat16;
  if (data.has_cache) {
    kv_fp16 =
        kv_fp16 &&
        k_cache.tensor_desc.GetDataType() == ::ml_drift::DataType::kFloat16 &&
        v_cache.tensor_desc.GetDataType() == ::ml_drift::DataType::kFloat16;
  }
  const int kv_vec4_bytes = (kv_fp16 && gpu_info.SupportsFP16()) ? 8 : 16;
  int64_t local_mem_budget = kFlashLocalMemoryBudget;
  if (gpu_info.IsApiWebGpu()) {
    const int64_t webgpu_max =
        gpu_info.webgpu_info.max_compute_workgroup_storage_size > 0
            ? gpu_info.webgpu_info.max_compute_workgroup_storage_size
            : 16 * 1024;
    local_mem_budget = std::min<int64_t>(local_mem_budget, webgpu_max);
  }
  // `GenerateFlashPrefillSdpaCode` uses cross-API `ucl::WaveMax` /
  // `ucl::WaveShuffleXor` (`ResolveWaveSimd`) for `wave_reduce` and assumes
  // every row lives inside one exact 32-lane subgroup.
  const bool allow_wave_reduce =
      SupportsExactWave32Shuffle(gpu_info) &&
      std::getenv("LRT_SDPA_FLASH_NO_WAVE") == nullptr;
  if (TryAddFlash2PrefillSdpa(ctx, data, q, k, v, k_cache, v_cache, mask, gate,
                              out, batch, seq_len, cache_len, d_slices,
                              gqa_ratio, kv_fp16, local_mem_budget,
                              allow_wave_reduce)) {
    RecordSdpaDecision(ctx, "prefill_flash2");
    return true;
  }
  const auto fits_config = [&](const FlashPrefillConfig& cfg, bool wave,
                               bool skip) {
    const int total_scores = cfg.key_block * cfg.q_per_thread;
    return cfg.threads > 0 && (cfg.threads & (cfg.threads - 1)) == 0 &&
           d_slices % cfg.threads_per_row == 0 && cfg.rows() % gqa_ratio == 0 &&
           (int64_t{cfg.key_block} * d_slices) % cfg.threads == 0 &&
           (wave || total_scores % cfg.threads_per_row == 0 ||
            cfg.threads_per_row % total_scores == 0) &&
           ::ml_drift::IsValidWorkgroup(gpu_info,
                                        ::ml_drift::int3(cfg.threads, 1, 1)) &&
           FlashLocalMemoryBytes(cfg, d_slices, kv_vec4_bytes, data.has_cache,
                                 /*ping_pong=*/false, wave,
                                 skip) <= local_mem_budget;
  };
  const bool want_skip_mask =
      FlashSkipMaskedTilesEnabled() && (data.has_cache || seq_len >= 256);
  if (std::getenv("LRT_SDPA_FLASH_CFG") == nullptr) {
    bool selected = false;
    if (allow_wave_reduce && d_slices >= 64 && d_slices % 16 == 0) {
      // On Apple Metal / Wave32 GPUs, holding `q_per_thread = 2` query tokens
      // per thread doubles `block_q` (`2 -> 4` for GQA-8) and halves `k_tile`
      // / `v_tile` threadgroup reads while staying in 64 regs and 16 KiB TG
      // memory (2 WGs/core).
      const FlashPrefillConfig wave_q2{256, 16, 8, 2};
      const FlashPrefillConfig wave_q1{256, 16, 8, 1};
      if (seq_len >= 16 &&
          fits_config(wave_q2, /*wave=*/true, want_skip_mask)) {
        config = wave_q2;
        selected = true;
      } else if (fits_config(wave_q1, /*wave=*/true, want_skip_mask)) {
        config = wave_q1;
        selected = true;
      }
    }
    if (!selected && !allow_wave_reduce) {
      // On non-subgroup OpenCL GPUs (e.g. NVIDIA), raise `block_q` to `4..8`
      // with `kb = 8` and `q_per_thread = 2` so every thread is active during
      // `partials` reduction and KV DRAM traffic drops 4x-8x vs `128x16x4`.
      const FlashPrefillConfig ocl_q2_t8{256, 8, 8, 2};
      const FlashPrefillConfig ocl_q2_t16{256, 16, 8, 2};
      const FlashPrefillConfig ocl_q1_t8{128, 8, 8, 1};
      if (seq_len >= 32 && d_slices >= 32 &&
          fits_config(ocl_q2_t8, /*wave=*/false, want_skip_mask)) {
        config = ocl_q2_t8;
        selected = true;
      } else if (seq_len >= 16 && d_slices >= 64 &&
                 fits_config(ocl_q2_t16, /*wave=*/false, want_skip_mask)) {
        config = ocl_q2_t16;
        selected = true;
      } else if (fits_config(ocl_q1_t8, /*wave=*/false, want_skip_mask)) {
        config = ocl_q1_t8;
        selected = true;
      }
    }
    if (!selected &&
        (d_slices >= 64 ||
         FlashLocalMemoryBytes(config, d_slices, kv_vec4_bytes, data.has_cache,
                               /*ping_pong=*/false,
                               /*wave_reduce=*/allow_wave_reduce,
                               want_skip_mask) > local_mem_budget)) {
      config.key_block = 4;
      config.q_per_thread = 1;
      if (d_slices >= 64 && d_slices % 16 == 0 &&
          (config.threads / 16) >= gqa_ratio &&
          (config.threads / 16) % gqa_ratio == 0) {
        config.threads_per_row = 16;
      } else if (d_slices % 8 == 0 && (config.threads / 8) >= gqa_ratio &&
                 (config.threads / 8) % gqa_ratio == 0) {
        config.threads_per_row = 8;
      } else {
        config.threads_per_row = 4;
      }
    }
  }
  const bool wave_reduce =
      allow_wave_reduce && config.threads % 32 == 0 &&
      config.threads_per_row <= 32 &&
      (config.threads_per_row & (config.threads_per_row - 1)) == 0 &&
      config.key_block % 4 == 0;
  const int total_scores = config.key_block * config.q_per_thread;
  if (config.threads <= 0 || (config.threads & (config.threads - 1)) != 0 ||
      d_slices % config.threads_per_row != 0 ||
      config.rows() % gqa_ratio != 0 ||
      (int64_t{config.key_block} * d_slices) % config.threads != 0 ||
      (!wave_reduce && total_scores % config.threads_per_row != 0 &&
       config.threads_per_row % total_scores != 0)) {
    return SkipSdpaPrefill(ctx, "flash_skip_tile_config");
  }
  if (data.has_cache && cache_len % 4 != 0) {
    return SkipSdpaPrefill(ctx, "flash_skip_cache_alignment");
  }
  if (!::ml_drift::IsValidWorkgroup(gpu_info,
                                     ::ml_drift::int3(config.threads, 1, 1))) {
    return SkipSdpaPrefill(ctx, "flash_skip_workgroup");
  }
  const bool skip_masked_tiles =
      want_skip_mask && config.key_block % 4 == 0 &&
      config.threads >= kFlashSuperTileTiles &&
      FlashLocalMemoryBytes(config, d_slices, kv_vec4_bytes, data.has_cache,
                            /*ping_pong=*/false, wave_reduce,
                            /*skip_masked_tiles=*/true) <= local_mem_budget;
  const bool ping_pong =
      FlashLocalMemoryBytes(config, d_slices, kv_vec4_bytes, data.has_cache,
                            /*ping_pong=*/true, wave_reduce,
                            skip_masked_tiles) <= local_mem_budget;
  if (!ping_pong &&
      FlashLocalMemoryBytes(config, d_slices, kv_vec4_bytes, data.has_cache,
                            /*ping_pong=*/false, wave_reduce,
                            skip_masked_tiles) > local_mem_budget) {
    return SkipSdpaPrefill(ctx, "flash_skip_local_memory");
  }

  const int base_block_q = config.rows() / gqa_ratio;
  const int block_q = base_block_q * config.q_per_thread;
  const int64_t num_q_tiles_64 = (int64_t{seq_len} + block_q - 1) / block_q;
  if (num_q_tiles_64 > std::numeric_limits<int>::max() ||
      !CheckGridProductFitsInt("GqaSdpaGate", "flash_prefill x", config.threads,
                               num_q_tiles_64, batch)
           .ok()) {
    return SkipSdpaPrefill(ctx, "flash_skip_grid");
  }
  const int num_q_tiles = static_cast<int>(num_q_tiles_64);
  const int spt = d_slices / config.threads_per_row;
  const bool q_half_storage =
      kv_fp16 &&
      q.tensor_desc.GetDataType() == ::ml_drift::DataType::kFloat16 &&
      config.q_per_thread * spt >= 16;
  auto op = std::make_unique<FixedWorkgroupOp>(
      ::ml_drift::int3(config.threads * num_q_tiles * batch, data.num_kv_heads,
                       1),
      ::ml_drift::int3(config.threads, 1, 1));
  std::vector<MlDriftTensorHandle> srcs = {q, k, v};
  op->AddSrcTensor("q", q.tensor_desc);
  op->AddSrcTensor("k", k.tensor_desc);
  op->AddSrcTensor("v", v.tensor_desc);
  if (data.has_cache) {
    op->AddSrcTensor("k_cache", k_cache.tensor_desc);
    op->AddSrcTensor("v_cache", v_cache.tensor_desc);
    srcs.push_back(k_cache);
    srcs.push_back(v_cache);
  }
  op->AddSrcTensor("mask", mask.tensor_desc);
  srcs.push_back(mask);
  if (data.has_gate) {
    op->AddSrcTensor("gate", gate.tensor_desc);
    srcs.push_back(gate);
  }
  op->AddDstTensor("out", out.tensor_desc);
  op->args_.AddInt("seq_len", seq_len);
  op->args_.AddInt("cache_len", cache_len);
  if (data.has_cache) {
    op->args_.AddInt("cache_slices", cache_len / 4);
  }
  op->args_.AddFloat("scale", data.scale);
  op->code_ = GenerateFlashPrefillSdpaCode(
      gpu_info, config, d_slices, gqa_ratio, num_q_tiles, data.has_cache,
      data.has_gate, kv_fp16 ? "half4" : "float4", ping_pong, wave_reduce,
      skip_masked_tiles, q_half_storage, data.sliding_window);
  if (wave_reduce) {
    ResolveWaveSimd(gpu_info, &op->code_);
  }
  ctx.gpu_model_builder->AddGpuOperation(srcs, {out}, std::move(op),
                                         "gqa_sdpa_flash_prefill");
  RecordSdpaDecision(ctx, "prefill_flash");
  if (ctx.sdpa_stats != nullptr) {
    ctx.sdpa_stats->Record(absl::StrCat(
        "prefill_tile_", config.threads, "x", config.threads_per_row, "x",
        config.key_block, "x", config.q_per_thread));
  }
  return true;
}

// --- GEMM-style GQA prefill SDPA ---------------------------------------------

constexpr int kGemmPrefillMinSeqLen = 256;
constexpr int kAppleGemmPrefillMinSeqLen = 64;

absl::string_view PrefillSdpaOverride() {
  const char* env = std::getenv("LRT_SDPA_PREFILL");
  return env != nullptr ? absl::string_view(env) : absl::string_view();
}

absl::StatusOr<bool> TryAddGemmPrefillSdpa(
    MlDriftBuildContext& ctx, const GqaSdpaGateOperation& data,
    const MlDriftTensorHandle& q, const MlDriftTensorHandle& k,
    const MlDriftTensorHandle& v, const MlDriftTensorHandle& k_cache,
    const MlDriftTensorHandle& v_cache, const MlDriftTensorHandle& mask,
    const MlDriftTensorHandle& gate, const MlDriftTensorHandle& out, int batch,
    int seq_len, int cache_len, int d_slices) {
  if (seq_len <= 1) return false;
  const absl::string_view override_kernel = PrefillSdpaOverride();
  if (override_kernel == "legacy" || override_kernel == "flash") {
    return SkipSdpaPrefill(ctx, "gemm_skip_override");
  }
  ::ml_drift::GpuModelBuilder& builder = *ctx.gpu_model_builder;
  const ::ml_drift::GpuInfo& gpu_info = builder.gpu_info();
  const int default_min_seq_len = gpu_info.IsApple()
                                      ? kAppleGemmPrefillMinSeqLen
                                      : kGemmPrefillMinSeqLen;
  const int min_seq_len = override_kernel == "gemm" ? 2 : default_min_seq_len;
  if (batch != 1) return SkipSdpaPrefill(ctx, "gemm_skip_batch");
  if (seq_len < min_seq_len) {
    return SkipSdpaPrefill(ctx, "gemm_skip_short_sequence");
  }
  if (data.num_kv_heads <= 0 || data.num_heads % data.num_kv_heads != 0) {
    return SkipSdpaPrefill(ctx, "gemm_skip_heads");
  }
  if (data.has_cache) {
    // Same gate as `SupportsConvWaveMatrixApple`: the cached path relies on the
    // FP16 MPP convolutions (MSL 4.0, cooperative tensor inputs) and its logits
    // buffer is sized for FP16.
    if (!gpu_info.SupportsAppleWaveMatrix16x16x16() ||
        gpu_info.metal_info.has_bugs_with_mpp) {
      return SkipSdpaPrefill(ctx, "gemm_skip_cache_mpp");
    }
    if (q.tensor_desc.GetDataType() != ::ml_drift::DataType::kFloat16) {
      return SkipSdpaPrefill(ctx, "gemm_skip_cache_precision");
    }
    if (std::getenv("LRT_SDPA_NO_CACHED_GEMM") != nullptr) {
      return SkipSdpaPrefill(ctx, "gemm_skip_cache_disabled");
    }
    if (cache_len <= 0 || cache_len % 4 != 0) {
      return SkipSdpaPrefill(ctx, "gemm_skip_cache_length");
    }
  }
  const int gqa_ratio = data.num_heads / data.num_kv_heads;
  const int head_dim = d_slices * 4;
  // The kernels below index K and V over `[0, seq_len)` tokens per KV head
  // (plus `[0, cache_len)` from `k_cache`/`v_cache` when `data.has_cache`).
  const ::ml_drift::BHWC kv_shape(1, data.num_kv_heads, seq_len, head_dim);
  if (k.tensor_desc.GetBHWCShape() != kv_shape ||
      v.tensor_desc.GetBHWCShape() != kv_shape) {
    return SkipSdpaPrefill(ctx, "gemm_skip_kv_shape");
  }
  if (data.has_cache) {
    const ::ml_drift::BHWC k_cache_shape = k_cache.tensor_desc.GetBHWCShape();
    const ::ml_drift::BHWC v_cache_shape = v_cache.tensor_desc.GetBHWCShape();
    // Allow extra trailing KV head slots in `k_cache`/`v_cache` (for example,
    // a sparse-attention indexer key head stored at `h = num_kv_heads`);
    // `pack_kv` only reads `h in [0, num_kv_heads)`.
    if (k_cache_shape.b != 1 || k_cache_shape.h < data.num_kv_heads ||
        k_cache_shape.w != cache_len || k_cache_shape.c != head_dim ||
        v_cache_shape.b != 1 || v_cache_shape.h < data.num_kv_heads ||
        v_cache_shape.w != cache_len || v_cache_shape.c != head_dim) {
      return SkipSdpaPrefill(ctx, "gemm_skip_cache_shape");
    }
  }
  const int total_kv = data.has_cache ? (cache_len + seq_len) : seq_len;
  const int64_t rows_64 = int64_t{gqa_ratio} * seq_len;
  if (rows_64 > std::numeric_limits<int>::max()) {
    return SkipSdpaPrefill(ctx, "gemm_skip_row_overflow");
  }
  const int rows = static_cast<int>(rows_64);
  if (data.has_cache) {
    // Cap the intermediate `[1, num_kv_heads, rows, total_kv]` FP16 logits
    // buffer to <= 128 MiB (64M elements) so 1K/2K chunked prefill runs on
    // Apple M5 MPP without blowing the 24 GB MacBook memory budget on huge
    // contexts.
    constexpr int64_t kMaxCachedGemmLogitElements = 64LL * 1024 * 1024;
    if (int64_t{data.num_kv_heads} * rows_64 * total_kv >
        kMaxCachedGemmLogitElements) {
      return SkipSdpaPrefill(ctx, "gemm_skip_cache_logits_limit");
    }
  }
  const ::ml_drift::DataType act_type = q.tensor_desc.GetDataType();

  // On Apple GPUs when `total_kv % 4 == 0` and K/V match the activation type,
  // pack K and V directly into `FullyConnectedExternalWeights` weight layouts
  // (`O4I4` and `I4O4` buffers) in a single pass. This eliminates
  // `BatchedMatMul`'s extra `Transpose` + `ConverterToConvWeights` passes and
  // unlocks `ConvAppleMPP` directly with zero `WeightsConverter` passes.
  const int64_t packed_elements_64 =
      static_cast<int64_t>(data.num_kv_heads) * total_kv * head_dim;
  const bool cache_types_match =
      !data.has_cache || (k_cache.tensor_desc.GetDataType() == act_type &&
                          v_cache.tensor_desc.GetDataType() == act_type);
  const bool pack_kv_as_weights =
      BoolFromEnv("LRT_SDPA_PACK_KV").value_or(gpu_info.IsApple()) &&
      total_kv % 4 == 0 && k.tensor_desc.GetDataType() == act_type &&
      v.tensor_desc.GetDataType() == act_type && cache_types_match &&
      packed_elements_64 <= std::numeric_limits<int>::max();
  if (data.has_cache && !pack_kv_as_weights) {
    return SkipSdpaPrefill(ctx, "gemm_skip_cache_packing");
  }

  // 1. Fold and scale the queries. Keep `gqa_sdpa_fold_q` as a single-output
  //    producer so Apple M5 `ToDHWBCC4` can merge into it.
  MlDriftTensorHandle q_folded = builder.AddTensor(
      ::ml_drift::BHWC(1, data.num_kv_heads, rows, head_dim), act_type);
  {
    auto op = std::make_unique<FixedWorkgroupOp>(
        ::ml_drift::int3(seq_len, data.num_heads, d_slices),
        ::ml_drift::int3(64, 1, 1));
    op->AddSrcTensor("q", q.tensor_desc);
    op->AddDstTensor("dst", q_folded.tensor_desc);
    op->args_.AddInt("seq_len", seq_len);
    op->args_.AddFloat("scale", data.scale);
    op->code_ = absl::StrCat(R"(MAIN_FUNCTION($0) {
  int t = ucl::GetGlobalId<0>();
  int h_q = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (t >= args.seq_len || h_q >= )",
                             data.num_heads, " || s >= ", d_slices, R"() return;
  float4 val = ucl::Convert<float4>(args.q.Read(t, h_q, s)) * args.scale;
  args.dst::type lrt_wv = ucl::Convert<args.dst::type>(val);
  args.dst.Write(lrt_wv, (h_q % )",
                             gqa_ratio, ") * args.seq_len + t, h_q / ",
                             gqa_ratio, R"(, s);
}
)");
    builder.AddGpuOperation({q}, {q_folded}, std::move(op), "gqa_sdpa_fold_q");
  }

  MlDriftTensorHandle logits;
  MlDriftTensorHandle v_packed;
  if (pack_kv_as_weights) {
    const int kv_slices = total_kv / 4;
    const int packed_elements = static_cast<int>(packed_elements_64);
    ::ml_drift::TensorDescriptor k_packed_desc(
        act_type, ::ml_drift::TensorStorageType::kBuffer,
        ::ml_drift::Layout::kLinear);
    k_packed_desc.SetBHWCShape(::ml_drift::BHWC(1, 1, 1, packed_elements));
    MlDriftTensorHandle k_packed = builder.AddTensor(k_packed_desc);

    ::ml_drift::TensorDescriptor v_packed_desc(
        act_type, ::ml_drift::TensorStorageType::kBuffer,
        ::ml_drift::Layout::kLinear);
    v_packed_desc.SetBHWCShape(::ml_drift::BHWC(1, 1, 1, packed_elements));
    v_packed = builder.AddTensor(v_packed_desc);

    auto pack_op = std::make_unique<FixedWorkgroupOp>(
        ::ml_drift::int3(total_kv, data.num_kv_heads, d_slices),
        ::ml_drift::int3(64, 1, 1));
    std::vector<MlDriftTensorHandle> pack_srcs = {k, v};
    pack_op->AddSrcTensor("k", k.tensor_desc);
    pack_op->AddSrcTensor("v", v.tensor_desc);
    if (data.has_cache) {
      pack_op->AddSrcTensor("k_cache", k_cache.tensor_desc);
      pack_op->AddSrcTensor("v_cache", v_cache.tensor_desc);
      pack_srcs.push_back(k_cache);
      pack_srcs.push_back(v_cache);
    }
    pack_op->AddDstTensor("k_packed", k_packed.tensor_desc);
    pack_op->AddDstTensor("v_packed", v_packed.tensor_desc);
    std::string kv_reads;
    if (data.has_cache) {
      kv_reads = absl::StrCat(
          "  args.k_packed::type kv;\n"
          "  args.v_packed::type vv;\n"
          "  if (t < ",
          cache_len,
          ") {\n"
          "    kv = args.k_cache.Read(t, h, s);\n"
          "    vv = args.v_cache.Read(t, h, s);\n"
          "  } else {\n"
          "    kv = args.k.Read(t - ",
          cache_len,
          ", h, s);\n"
          "    vv = args.v.Read(t - ",
          cache_len,
          ", h, s);\n"
          "  }\n");
    } else {
      kv_reads =
          "  args.k_packed::type kv = args.k.Read(t, h, s);\n"
          "  args.v_packed::type vv = args.v.Read(t, h, s);\n";
    }
    pack_op->code_ = absl::StrCat(
        "MAIN_FUNCTION($0) {\n"
        "  int t = ucl::GetGlobalId<0>();\n"
        "  int h = ucl::GetGlobalId<1>();\n"
        "  int s = ucl::GetGlobalId<2>();\n"
        "  if (t >= ",
        total_kv, " || h >= ", data.num_kv_heads, " || s >= ", d_slices,
        ") return;\n", kv_reads, "  int k_idx = ((h * ", d_slices, " + s) * ",
        kv_slices, " + (t >> 2)) * 4 + (t & 3);\n"
        "  args.k_packed.WriteLinear(kv, k_idx);\n"
        "  int v_idx = ((h * ",
        kv_slices, " + (t >> 2)) * ", d_slices,
        " + s) * 4 + (t & 3);\n"
        "  args.v_packed.WriteLinear(vv, v_idx);\n"
        "}\n");
    builder.AddGpuOperation(pack_srcs, {k_packed, v_packed}, std::move(pack_op),
                            "gqa_sdpa_pack_kv");

    ::ml_drift::GpuModelBuilder::Weights k_weights;
    k_weights.shape =
        ::ml_drift::OHWI(total_kv, data.num_kv_heads, 1, head_dim);
    k_weights.desc.type = act_type;
    k_weights.desc.layout = ::ml_drift::WeightsLayout::kOSpatialIOGroupO4I4;
    k_weights.desc.output_group_size = kv_slices;
    k_weights.weights = k_packed;
    LRT_TENSOR_ASSIGN_OR_RETURN(
        logits, builder.FullyConnectedExternalWeights(q_folded, k_weights));
  } else {
    // 2. Logits [1, kv_heads, gqa * T, T].
    ::ml_drift::BatchedMatMulAttributes bmm1_attr;
    bmm1_attr.transpose_right = true;
    LRT_TENSOR_ASSIGN_OR_RETURN(logits,
                                builder.BatchedMatMul(q_folded, k, bmm1_attr));
  }

  // 3. Mask: ML Drift broadcasts the [1, 1, T, total_kv] mask over the KV heads
  //    and reads mask row `w % T` for folded row `w`; the add is fused into the
  //    epilogue of the logits matmul.
  MlDriftTensorHandle masked_logits = builder.Add(logits, mask);

  // 4. Context [1, kv_heads, gqa * T, D]: use fused `SoftmaxReduce` when the
  //    GPU avoids register spilling on fused `src_exp` (Adreno, PowerVR,
  //    Apple), or standalone `Softmax` on Mali at `seq_len >= 64`.
  const bool use_fused_softmax =
      builder.UseFusedSoftmaxWithBatchedMatMul(masked_logits);
  MlDriftTensorHandle attn_input = masked_logits;
  MlDriftTensorHandle softmax_stats;
  if (use_fused_softmax) {
    softmax_stats = builder.SoftmaxReduce(masked_logits);
  } else {
    attn_input = builder.Softmax(masked_logits);
  }
  MlDriftTensorHandle context;
  if (pack_kv_as_weights) {
    ::ml_drift::GpuModelBuilder::Weights v_weights;
    v_weights.shape =
        ::ml_drift::OHWI(head_dim, data.num_kv_heads, 1, total_kv);
    v_weights.desc.type = act_type;
    v_weights.desc.layout = ::ml_drift::WeightsLayout::kOSpatialIOGroupI4O4;
    v_weights.desc.output_group_size = d_slices;
    v_weights.weights = v_packed;
    LRT_TENSOR_ASSIGN_OR_RETURN(
        context, builder.FullyConnectedExternalWeights(
                     attn_input, v_weights, /*biases=*/nullptr,
                     use_fused_softmax ? &softmax_stats : nullptr));
  } else {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        context, builder.BatchedMatMul(
                     attn_input, v, ::ml_drift::BatchedMatMulAttributes(),
                     use_fused_softmax ? &softmax_stats : nullptr));
  }

  // 5. Unfold to [1, T, heads * D] and apply the optional gate.
  {
    auto op = std::make_unique<FixedWorkgroupOp>(
        ::ml_drift::int3(seq_len, data.num_heads, d_slices),
        ::ml_drift::int3(64, 1, 1));
    op->AddSrcTensor("context", context.tensor_desc);
    std::vector<MlDriftTensorHandle> srcs = {context};
    if (data.has_gate) {
      op->AddSrcTensor("gate", gate.tensor_desc);
      srcs.push_back(gate);
    }
    op->AddDstTensor("out", out.tensor_desc);
    op->args_.AddInt("seq_len", seq_len);
    std::string code = absl::StrCat(R"(MAIN_FUNCTION($0) {
  int t = ucl::GetGlobalId<0>();
  int h_q = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (t >= args.seq_len || h_q >= )",
                                    data.num_heads, " || s >= ", d_slices,
                                    R"() return;
  float4 val = ucl::Convert<float4>(args.context.Read((h_q % )",
                                    gqa_ratio, ") * args.seq_len + t, h_q / ",
                                    gqa_ratio, R"(, s));
  int c = h_q * )",
                                    d_slices, " + s;\n");
    if (data.has_gate) {
      absl::StrAppend(
          &code,
          "  val = val / (ucl::Init<float4>(1.0f) + "
          "exp(-ucl::Convert<float4>(args.gate.Read(t, 0, c))));\n");
    }
    absl::StrAppend(&code,
                    "  args.out::type lrt_wv = "
                    "ucl::Convert<args.out::type>(val);\n"
                    "  args.out.Write(lrt_wv, t, 0, c);\n}\n");
    op->code_ = std::move(code);
    builder.AddGpuOperation(srcs, {out}, std::move(op), "gqa_sdpa_unfold_gate");
  }
  RecordSdpaDecision(ctx, data.has_cache ? "prefill_gemm_cached"
                                         : "prefill_gemm");
  return true;
}

// --- head_dim-128 kernels (`d_slices == 32`, e.g. Qwen3) ---------------------

// `LRT_QKV_PREP=generic` / `LRT_SDPA_DECODE=generic` select the generic
// one-thread-per-head kernels instead of the head_dim-128 paths below;
// `LRT_SDPA_SPLIT_KV=generic` disables the 32-lane split-KV SDPA kernels
// (decode and short multi-token passes) in `GqaSdpaGateOperation`.
bool GenericKernelRequested(const char* env_name) {
  const char* env = std::getenv(env_name);
  return env != nullptr && absl::string_view(env) == "generic";
}

// Whether the 32-lane head_dim-128 decode SDPA work groups sum their dot
// products with SIMD shuffles (`LRT_SDPA_DECODE_WAVE=0|1`; enabled by default
// whenever `SupportsWave32Vec4Shuffle(gpu_info)` is true) instead of local
// memory and barriers.
bool UseWaveDecodeSdpa(const ::ml_drift::GpuInfo& gpu_info) {
  if (const char* env = std::getenv("LRT_SDPA_DECODE_WAVE")) {
    if (absl::string_view(env) == "0") return false;
    if (absl::string_view(env) == "1") {
      return SupportsWave32Vec4Shuffle(gpu_info);
    }
  }
  return SupportsWave32Vec4Shuffle(gpu_info);
}

// Whether an Intel OpenCL GPU supports forcing its native 16-lane subgroup
// (`cl_intel_required_subgroup_size`) with scalar `sub_group_reduce_add`.
// Combining two 16-lane subgroups per 32-lane head workgroup keeps native
// SIMD16 EU occupancy while halving barriers and cutting SLM usage 16x.
bool UseWave16IntelDecodeSdpa(const ::ml_drift::GpuInfo& gpu_info) {
  if (!gpu_info.IsApiOpenCl() || !gpu_info.IsIntel() ||
      gpu_info.opencl_info.IsCLVK()) {
    return false;
  }
  if (const char* env = std::getenv("LRT_SDPA_DECODE_WAVE")) {
    if (absl::string_view(env) == "0") return false;
  }
  return HasOpenClSubgroups(gpu_info) &&
         gpu_info.SupportsSubGroupWithSize(16) &&
         gpu_info.SupportsExtension("cl_intel_required_subgroup_size");
}

// Number of head groups packed along local dimension Y of a decode SDPA
// workgroup: 1 on 32-wide wave GPUs, or 2 (64 threads = `32 x 2`) on 64-wide
// wave GPUs (e.g. Adreno / Wave64) when `total_y_groups` is even so a full
// 64-lane wave is occupied without spanning two subgroups in wave-32 mode.
int DecodeSdpaHead128GroupsPerWorkgroup(const ::ml_drift::GpuInfo& gpu_info,
                                        bool wave, int total_y_groups) {
  if (!wave && gpu_info.SupportsSubGroupWithSize(64) &&
      !gpu_info.IsWaveSizeEqualTo32() && total_y_groups % 2 == 0) {
    return 2;
  }
  return 1;
}

// Number of KV splits of the head_dim-128 decode SDPA over `kv_len` keys
// (`LRT_SDPA_DECODE_SPLITS` overrides):
// - Optimized desktop OpenCL (`opt_enabled`): targets `max(128, 8 * CUs)`
//   workgroups, up to 63 (long context / `<= 2` groups) or 31 odd splits with
//   at least 32 keys per split (odd to stay coprime with power-of-2 QSA
//   strides).
// - Default / Metal fallback: targets at least 32 workgroups (or one per CU on
//   Metal) while keeping at least 64 keys per split (32 on Metal), at most 16.
int DecodeSdpaHead128Splits(int kv_len, int head_groups,
                            const ::ml_drift::GpuInfo& gpu_info,
                            bool opt_enabled) {
  if (const char* env = std::getenv("LRT_SDPA_DECODE_SPLITS")) {
    int value = 0;
    if (absl::SimpleAtoi(env, &value) && value >= 1 && value <= 256) {
      return value;
    }
  }
  const bool is_metal = gpu_info.IsApiMetal();
  const int safe_groups = std::max(1, head_groups);
  if (opt_enabled && gpu_info.IsApiOpenCl() && !gpu_info.IsAdreno() &&
      !gpu_info.IsMali()) {
    const int target_wgs = std::max(128, gpu_info.GetComputeUnitsCount() * 8);
    const int target_splits = (target_wgs + safe_groups - 1) / safe_groups;
    const int split_cap = (kv_len >= 2048 || safe_groups <= 2) ? 63 : 31;
    const int max_splits = std::clamp(kv_len / 32, 1, split_cap);
    int splits =
        std::clamp(std::max(kv_len / 64, target_splits), 1, max_splits);
    // Keep split count odd when > 1 so strided `b_idx += splits` is coprime
    // with power-of-2 block-sparse (QSA 64-token) strides and avoids split
    // aliasing / load imbalance.
    if (splits > 1 && (splits & 1) == 0) {
      --splits;
    }
    return splits;
  }
  const int target_wgs =
      is_metal ? std::max(32, gpu_info.GetComputeUnitsCount()) : 32;
  const int min_keys_per_split = is_metal ? 32 : 64;
  const int target_splits = (target_wgs + safe_groups - 1) / safe_groups;
  const int max_splits = std::clamp(kv_len / min_keys_per_split, 1, 16);
  return std::clamp(std::max(kv_len / 128, target_splits), 1, max_splits);
}

// Emits the fused Q-only RMSNorm, rotate-half RoPE, and scale prologue for
// `GenerateDecodeSdpaHead128Code` when `inline_q_prep` is enabled.
void AppendDecodeSdpaHead128InlineQPrepCode(const ::ml_drift::GpuInfo& gpu_info,
                                            int d_slices, int heads, int spt,
                                            bool wave, bool wave16,
                                            int active_rot_slices,
                                            std::string* c) {
  for (int g = 0; g < heads; ++g) {
    absl::StrAppend(c, "  int q_base_", g, " = (h_q0 + ", g, ") * ", d_slices,
                    ";\n");
    for (int s = 0; s < spt; ++s) {
      absl::StrAppend(c, "  float4 q", g, "_", s,
                      " = ucl::Convert<float4>(args.q.Read(0, B, q_base_", g,
                      " + tid + ", s * 32, "));\n", "  float4 acc", g, "_", s,
                      " = ucl::Init<float4>(0.0f);\n");
    }
    absl::StrAppend(c, "  float m", g, " = -1e30f;\n", "  float l", g,
                    " = 0.0f;\n");
  }
  if (wave) {
    for (int g = 0; g < heads; ++g) {
      absl::StrAppend(c, "  float4 qsq_", g, " = ucl::Init<float4>(");
      for (int s = 0; s < spt; ++s) {
        absl::StrAppend(c, s == 0 ? "" : " + ", "dot(q", g, "_", s, ", q", g,
                        "_", s, ")");
      }
      absl::StrAppend(c, ", 0.0f, 0.0f, 0.0f);\n");
      if (gpu_info.IsApiMetal()) {
        absl::StrAppend(c, "  qsq_", g, " = ucl::WaveSum(qsq_", g, ");\n");
      } else {
        for (int offset = 16; offset >= 1; offset /= 2) {
          absl::StrAppend(c, "  qsq_", g, " += ucl::WaveShuffleXor(qsq_", g,
                          ", ", offset, "u);\n");
        }
      }
      absl::StrAppend(c, "  float inv_rms_", g, " = rsqrt(qsq_", g,
                      ".x * args.q_inv_dim + args.q_eps);\n");
    }
  } else if (wave16) {
    for (int g = 0; g < heads; ++g) {
      absl::StrAppend(c, "  float qsq_sg_", g, " = ucl::WaveSum(");
      for (int s = 0; s < spt; ++s) {
        absl::StrAppend(c, s == 0 ? "" : " + ", "dot(q", g, "_", s, ", q", g,
                        "_", s, ")");
      }
      absl::StrAppend(c, ");\n  if (sg_lane == 0) red[red_base + ", g * 2,
                      " + sg].x = qsq_sg_", g, ";\n");
    }
    absl::StrAppend(c, "  ucl::SyncThreads<WorkGroup, Local>();\n");
    for (int g = 0; g < heads; ++g) {
      absl::StrAppend(c, "  float qsq_", g, " = red[red_base + ", g * 2,
                      "].x + red[red_base + ", g * 2 + 1, "].x;\n",
                      "  float inv_rms_", g, " = rsqrt(qsq_", g,
                      " * args.q_inv_dim + args.q_eps);\n");
    }
    absl::StrAppend(c, "  buf = ", heads * 2, ";\n");
  } else {
    for (int g = 0; g < heads; ++g) {
      absl::StrAppend(c, "  red[red_base + ", g * 32,
                      " + tid] = ucl::Init<float4>(");
      for (int s = 0; s < spt; ++s) {
        absl::StrAppend(c, s == 0 ? "" : " + ", "dot(q", g, "_", s, ", q", g,
                        "_", s, ")");
      }
      absl::StrAppend(c, ", 0.0f, 0.0f, 0.0f);\n");
    }
    absl::StrAppend(c, "  ucl::SyncThreads<WorkGroup, Local>();\n",
                    "  for (int r = tid; r < ", heads * 8, "; r += 32) {\n",
                    "    int i = red_base + (r / 8) * 32 + r % 8;\n",
                    "    red[i] += red[i + 8] + red[i + 16] + red[i + 24];\n",
                    "  }\n", "  ucl::SyncThreads<WorkGroup, Local>();\n");
    for (int g = 0; g < heads; ++g) {
      absl::StrAppend(c, "  float qsq_", g, " =");
      for (int i = 0; i < 8; ++i) {
        absl::StrAppend(c, i == 0 ? " " : " + ", "red[red_base + ",
                        g * 32 + i, "].x");
      }
      absl::StrAppend(c, ";\n  float inv_rms_", g, " = rsqrt(qsq_", g,
                      " * args.q_inv_dim + args.q_eps);\n");
    }
    absl::StrAppend(c, "  buf = ", heads * 32, ";\n");
  }
  for (int s = 0; s < spt; ++s) {
    absl::StrAppend(c, "  {\n",
                    "    float4 qn = ucl::Convert<float4>(args.q_norm.Read("
                    "0, 0, tid + ",
                    s * 32, "));\n");
    for (int g = 0; g < heads; ++g) {
      absl::StrAppend(c, "    q", g, "_", s, " *= inv_rms_", g, " * qn;\n");
    }
    absl::StrAppend(c, "  }\n");
  }
  if (spt == 1) {
    if (active_rot_slices > 0) {
      if (wave) {
        for (int g = 0; g < heads; ++g) {
          absl::StrAppend(c, "  float4 qp_", g, " = ucl::WaveShuffleXor(q", g,
                          "_0, 16u);\n");
        }
      } else {
        // Ensure every lane finished reading the RMS reduction from `red`
        // before reusing `red` to exchange rotate-half partners (`tid ^ 16`).
        absl::StrAppend(c, "  ucl::SyncThreads<WorkGroup, Local>();\n");
        for (int g = 0; g < heads; ++g) {
          absl::StrAppend(c, "  red[red_base + ", g * 32, " + tid] = q", g,
                          "_0;\n");
        }
        absl::StrAppend(c, "  ucl::SyncThreads<WorkGroup, Local>();\n");
        for (int g = 0; g < heads; ++g) {
          absl::StrAppend(c, "  float4 qp_", g, " = red[red_base + ", g * 32,
                          " + (tid ^ 16)];\n");
        }
        absl::StrAppend(c, "  ucl::SyncThreads<WorkGroup, Local>();\n");
      }
      const bool partial = active_rot_slices < 16;
      if (partial) {
        absl::StrAppend(c, "  if ((tid & 15) < ", active_rot_slices, ") {\n");
      } else {
        absl::StrAppend(c, "  {\n");
      }
      absl::StrAppend(c,
                      "    float4 c0 = ucl::Convert<float4>("
                      "args.cos.Read(0, 0, tid));\n",
                      "    float4 sn0 = ucl::Convert<float4>("
                      "args.sin.Read(0, 0, tid));\n",
                      "    float sgn = (tid < 16) ? -1.0f : 1.0f;\n");
      for (int g = 0; g < heads; ++g) {
        absl::StrAppend(c, "    q", g, "_0 = q", g, "_0 * c0 + sgn * qp_", g,
                        " * sn0;\n");
      }
      absl::StrAppend(c, "  }\n");
    }
  } else {
    const int half_spt = spt / 2;
    auto append_inline_rope = [&](int s0, int s1, int slice_offset,
                                  int rot_limit) {
      if (rot_limit <= slice_offset) return;
      const bool partial = rot_limit < slice_offset + 32;
      if (partial) {
        absl::StrAppend(c, "  if (tid < ", rot_limit - slice_offset, ") {\n");
      } else {
        absl::StrAppend(c, "  {\n");
      }
      absl::StrAppend(
          c,
          "    float4 c0 = ucl::Convert<float4>(args.cos.Read(0, 0, tid + ",
          s0 * 32, "));\n",
          "    float4 sn0 = ucl::Convert<float4>(args.sin.Read(0, 0, tid + ",
          s0 * 32, "));\n",
          "    float4 c1 = ucl::Convert<float4>(args.cos.Read(0, 0, tid + ",
          s1 * 32, "));\n",
          "    float4 sn1 = ucl::Convert<float4>(args.sin.Read(0, 0, tid + ",
          s1 * 32, "));\n");
      for (int g = 0; g < heads; ++g) {
        absl::StrAppend(c, "    float4 rq0_", g, " = q", g, "_", s0,
                        " * c0 - q", g, "_", s1, " * sn0;\n",
                        "    float4 rq1_", g, " = q", g, "_", s1, " * c1 + q",
                        g, "_", s0, " * sn1;\n", "    q", g, "_", s0, " = rq0_",
                        g, ";\n", "    q", g, "_", s1, " = rq1_", g, ";\n");
      }
      absl::StrAppend(c, "  }\n");
    };
    append_inline_rope(0, half_spt, 0, active_rot_slices);
    if (half_spt == 2) {
      append_inline_rope(1, 3, 32, active_rot_slices);
    }
  }
  for (int g = 0; g < heads; ++g) {
    for (int s = 0; s < spt; ++s) {
      absl::StrAppend(c, "  q", g, "_", s, " *= args.scale;\n");
    }
  }
}

// Decode / small-batch verify SDPA (`seq_len` in `1..8`) for head_dim == 128,
// 256, or 512 (`d_slices` == 32, 64, or 128; `spt = d_slices / 32`). A 32-lane
// KV split of `heads` query heads sharing the same KV head (so every K / V row
// is read once per `heads` query heads). Lane `tid` owns slices `tid + s * 32`
// (`s in 0..spt-1`) of the queries, the K / V rows and the accumulators. For
// every block of 4 keys, the 4 dot products of each head are summed over the
// lanes using one of three mutually exclusive modes: 32-lane SIMD shuffles when
// `wave`, per-16-lane `sub_group_reduce_add` with one barrier combining each
// head's two subgroup partials when `wave16` (mutually exclusive with `wave`;
// `LRT_SDPA_DECODE_WAVE=0` disables both `wave` and Intel `wave16`), or 32-lane
// local memory otherwise, followed by an online-softmax update and the V
// accumulation. With `splits > 1`, split `part` covers its share of the key
// blocks and writes the unnormalized output and (max, sum) of each head for the
// reduce pass; otherwise the kernel writes the output.
std::string GenerateDecodeSdpaHead128Code(
    const ::ml_drift::GpuInfo& gpu_info, int d_slices, int heads, int splits,
    bool wave, bool wave16, int y_groups_per_wg, bool has_cache, bool has_gate,
    bool inline_q_prep = false, int active_rot_slices = 0, int seq_len = 1,
    float mask_skip_thresh = -1e4f) {
  static constexpr char kLane[] = "xyzw";
  const int spt = d_slices / 32;
  const std::string t_q_expr = seq_len > 1 ? "t_q" : "0";
  const std::string h_row_prefix = seq_len > 1 ? "h_row0" : "h_q0";
  const std::string thresh_str =
      mask_skip_thresh > -9000.0f ? "-8000.0f" : "-1e4f";
  std::string c;
  if (wave || wave16) {
    absl::StrAppend(&c, "#pragma OPENCL EXTENSION ucl_wave_simd: enable\n");
  }
  if (wave16) {
    absl::StrAppend(
        &c,
        "#pragma OPENCL EXTENSION cl_intel_required_subgroup_size : enable\n");
  }
  if (gpu_info.IsApiOpenCl()) {
    absl::StrAppend(&c, "__attribute__((reqd_work_group_size(32, ",
                    y_groups_per_wg, ", 1)))\n");
    if (wave16) {
      absl::StrAppend(&c, "__attribute__((intel_reqd_sub_group_size(16)))\n");
    }
  }
  absl::StrAppend(&c, "MAIN_FUNCTION($0) {\n",
                  "  int tid = ucl::GetLocalId<0>();\n",
                  "  int group_x = ucl::GetGroupId<0>();\n",
                  "  int part = group_x / args.k.Batch();\n",
                  "  int B = group_x % args.k.Batch();\n",
                  "  int h_q0 = ucl::GetGlobalId<1>() * ", heads, ";\n",
                  "  int h_kv = h_q0 / args.gqa_ratio;\n");
  if (seq_len > 1) {
    absl::StrAppend(&c, "  int t_q = ucl::GetGroupId<2>();\n");
    if (splits > 1) {
      absl::StrAppend(&c, "  int h_row0 = t_q * args.num_heads + h_q0;\n");
    }
  }
  if (!inline_q_prep) {
    absl::StrAppend(&c, "  args.q.SetBatchRef(B);\n");
  }
  absl::StrAppend(&c, "  args.k.SetBatchRef(B);\n",
                  "  args.v.SetBatchRef(B);\n",
                  "  args.mask.SetBatchRef(min(B, args.mask.Batch() - 1));\n");
  if (has_cache) {
    absl::StrAppend(&c, "  args.k_cache.SetBatchRef(B);\n",
                    "  args.v_cache.SetBatchRef(B);\n");
  }
  if (splits > 1) {
    absl::StrAppend(&c, "  args.partial_out.SetBatchRef(B);\n",
                    "  args.partial_ml.SetBatchRef(B);\n",
                    "  int b_start = part;\n",
                    "  int b_end = args.num_blocks;\n");
  } else {
    absl::StrAppend(&c, "  int b_start = 0;\n",
                    "  int b_end = args.num_blocks;\n");
  }
  if (wave16) {
    // Inline Q-prep with `spt == 1` (`d_slices == 32`) also exchanges rotate-
    // half pairs (`tid ^ 16`) through `red`, which needs `heads * 32` slots.
    const int red_stride =
        (inline_q_prep && spt == 1) ? std::max(2 * heads * 2, heads * 32)
                                    : 2 * heads * 2;
    absl::StrAppend(&c, "  __local float4 red[", y_groups_per_wg * red_stride,
                    "];\n", "  int red_base = ",
                    y_groups_per_wg > 1
                        ? absl::StrCat("ucl::GetLocalId<1>() * ", red_stride)
                        : "0",
                    ";\n", "  int sg = tid >> 4;\n",
                    "  int sg_lane = tid & 15;\n", "  int buf = 0;\n");
  } else if (!wave) {
    // Two buffers, so a fast lane cannot overwrite sums that a slow lane of a
    // multi-SIMD work group still reads.
    const int red_stride = 2 * heads * 32;
    absl::StrAppend(&c, "  __local float4 red[", y_groups_per_wg * red_stride,
                    "];\n", "  int red_base = ",
                    y_groups_per_wg > 1
                        ? absl::StrCat("ucl::GetLocalId<1>() * ", red_stride)
                        : "0",
                    ";\n", "  int buf = 0;\n");
  }
  if (inline_q_prep) {
    AppendDecodeSdpaHead128InlineQPrepCode(gpu_info, d_slices, heads, spt, wave,
                                           wave16, active_rot_slices, &c);
  } else {
    for (int g = 0; g < heads; ++g) {
      for (int s = 0; s < spt; ++s) {
        absl::StrAppend(
            &c, "  float4 q", g, "_", s, " = ucl::Convert<float4>(args.q.Read(",
            t_q_expr, ", h_q0 + ", g, ", tid + ", s * 32, ")) * args.scale;\n",
            "  float4 acc", g, "_", s, " = ucl::Init<float4>(0.0f);\n");
      }
      absl::StrAppend(&c, "  float m", g, " = -1e30f;\n", "  float l", g,
                      " = 0.0f;\n");
    }
  }
  // On Metal DCHWBC4 buffers, 16 consecutive FP16 `half4` keys span one 128 B
  // cache line per channel slice; grouping 4 consecutive 4-key blocks per
  // strided split step consumes each fetched cache line before advancing while
  // keeping masked global-cache work evenly balanced across splits.
  const bool group_cache_lines = gpu_info.IsApiMetal() && splits > 1;
  if (group_cache_lines) {
    absl::StrAppend(&c, "  int num_cl = (b_end + 3) / 4;\n",
                    "  for (int cl = b_start; cl < num_cl; cl += ", splits,
                    ") {\n", "    int b_lim = min(cl * 4 + 4, b_end);\n",
                    "    for (int b_idx = cl * 4; b_idx < b_lim; ++b_idx) {\n");
  } else {
    absl::StrAppend(&c, "  for (int b_idx = b_start; b_idx < b_end; b_idx += ",
                    splits, ") {\n");
  }
  absl::StrAppend(&c, "    int j_base = b_idx * 4;\n",
                  "    float4 m_vec = ucl::Convert<float4>(args.mask.Read(",
                  t_q_expr, ", 0, b_idx));\n",
                  "    if (j_base + 0 >= args.kv_len) m_vec.x = -1e30f;\n",
                  "    if (j_base + 1 >= args.kv_len) m_vec.y = -1e30f;\n",
                  "    if (j_base + 2 >= args.kv_len) m_vec.z = -1e30f;\n",
                  "    if (j_base + 3 >= args.kv_len) m_vec.w = -1e30f;\n",
                  "    if (max(max(m_vec.x, m_vec.y), max(m_vec.z, m_vec.w)) "
                  "< ",
                  thresh_str, ") {\n", "      continue;\n", "    }\n");
  for (int g = 0; g < heads; ++g) {
    absl::StrAppend(&c, "    float4 d", g, " = ucl::Init<float4>(0.0f);\n");
  }
  if (has_cache) {
    absl::StrAppend(
        &c,
        "    bool full_cache_block = (j_base + 3 < args.cache_len) && "
        "(min(min(m_vec.x, m_vec.y), min(m_vec.z, m_vec.w)) >= ",
        thresh_str, ");\n", "    if (full_cache_block) {\n");
    for (int s = 0; s < spt; ++s) {
      absl::StrAppend(
          &c, "      {\n", "        int sl = tid + ", s * 32, ";\n",
          "        float4 k0 = ucl::Convert<float4>(args.k_cache.Read(j_base + "
          "0, h_kv, sl));\n",
          "        float4 k1 = ucl::Convert<float4>(args.k_cache.Read(j_base + "
          "1, h_kv, sl));\n",
          "        float4 k2 = ucl::Convert<float4>(args.k_cache.Read(j_base + "
          "2, h_kv, sl));\n",
          "        float4 k3 = ucl::Convert<float4>(args.k_cache.Read(j_base + "
          "3, h_kv, sl));\n");
      for (int g = 0; g < heads; ++g) {
        absl::StrAppend(&c, "        d", g, " += ucl::Init<float4>(dot(q", g,
                        "_", s, ", k0), dot(q", g, "_", s, ", k1), dot(q", g,
                        "_", s, ", k2), dot(q", g, "_", s, ", k3));\n");
      }
      absl::StrAppend(&c, "      }\n");
    }
    absl::StrAppend(&c, "    } else {\n");
  }
  for (int i = 0; i < 4; ++i) {
    const std::string lane(1, kLane[i]);
    absl::StrAppend(&c, "    if (m_vec.", lane, " >= ", thresh_str, ") {\n",
                    "      int k_idx = j_base + ", i, ";\n");
    for (int s = 0; s < spt; ++s) {
      absl::StrAppend(&c, "      float4 k_", s, ";\n");
    }
    if (has_cache) {
      absl::StrAppend(&c, "      if (k_idx < args.cache_len) {\n");
      for (int s = 0; s < spt; ++s) {
        absl::StrAppend(&c, "        k_", s,
                        " = ucl::Convert<float4>(args.k_cache.Read(k_idx, "
                        "h_kv, tid + ",
                        s * 32, "));\n");
      }
      absl::StrAppend(&c, "      } else {\n");
      for (int s = 0; s < spt; ++s) {
        absl::StrAppend(&c, "        k_", s,
                        " = ucl::Convert<float4>(args.k.Read(k_idx - "
                        "args.cache_len, h_kv, tid + ",
                        s * 32, "));\n");
      }
      absl::StrAppend(&c, "      }\n");
    } else {
      for (int s = 0; s < spt; ++s) {
        absl::StrAppend(
            &c, "      k_", s,
            " = ucl::Convert<float4>(args.k.Read(k_idx, h_kv, tid + ", s * 32,
            "));\n");
      }
    }
    for (int g = 0; g < heads; ++g) {
      absl::StrAppend(&c, "      d", g, ".", lane, " = ");
      for (int s = 0; s < spt; ++s) {
        absl::StrAppend(&c, s == 0 ? "" : " + ", "dot(q", g, "_", s, ", k_", s,
                        ")");
      }
      absl::StrAppend(&c, ";\n");
    }
    absl::StrAppend(&c, "    }\n");
  }
  if (has_cache) {
    absl::StrAppend(&c, "    }\n");
  }
  if (wave) {
    for (int g = 0; g < heads; ++g) {
      if (gpu_info.IsApiMetal()) {
        absl::StrAppend(&c, "    d", g, " = ucl::WaveSum(d", g, ");\n");
      } else {
        for (int offset = 16; offset >= 1; offset /= 2) {
          absl::StrAppend(&c, "    d", g, " += ucl::WaveShuffleXor(d", g, ", ",
                          offset, "u);\n");
        }
      }
    }
  } else if (wave16) {
    for (int g = 0; g < heads; ++g) {
      absl::StrAppend(&c, "    d", g, " = ucl::Init<float4>(ucl::WaveSum(d", g,
                      ".x), ucl::WaveSum(d", g, ".y), ucl::WaveSum(d", g,
                      ".z), ucl::WaveSum(d", g, ".w));\n",
                      "    if (sg_lane == 0) red[red_base + buf + ", g * 2,
                      " + sg] = d", g, ";\n");
    }
    absl::StrAppend(&c, "    ucl::SyncThreads<WorkGroup, Local>();\n");
    for (int g = 0; g < heads; ++g) {
      absl::StrAppend(&c, "    d", g, " = red[red_base + buf + ", g * 2,
                      "] + red[red_base + buf + ", g * 2 + 1, "];\n");
    }
    absl::StrAppend(&c, "    buf = ", heads * 2, " - buf;\n");
  } else {
    for (int g = 0; g < heads; ++g) {
      absl::StrAppend(&c, "    red[red_base + buf + ", g * 32, " + tid] = d", g,
                      ";\n");
    }
    if (heads == 8) {
      // Fold 32 -> 4 in one 32-thread step (`tid >> 2` selects head `0..7`,
      // `tid & 3` selects slot `0..3`), halving broadcast SMEM reads per head.
      absl::StrAppend(
          &c, "    ucl::SyncThreads<WorkGroup, Local>();\n", "    {\n",
          "      int i = red_base + buf + (tid >> 2) * 32 + (tid & 3);\n",
          "      red[i] += red[i + 4] + red[i + 8] + red[i + 12] + "
          "red[i + 16] + red[i + 20] + red[i + 24] + red[i + 28];\n",
          "    }\n", "    ucl::SyncThreads<WorkGroup, Local>();\n");
      for (int g = 0; g < heads; ++g) {
        absl::StrAppend(&c, "    d", g, " = red[red_base + buf + ", g * 32,
                        "] + red[red_base + buf + ", g * 32 + 1,
                        "] + red[red_base + buf + ", g * 32 + 2,
                        "] + red[red_base + buf + ", g * 32 + 3, "];\n");
      }
    } else {
      absl::StrAppend(&c, "    ucl::SyncThreads<WorkGroup, Local>();\n",
                      "    for (int r = tid; r < ", heads * 8, "; r += 32) {\n",
                      "      int i = red_base + buf + (r / 8) * 32 + r % 8;\n",
                      "      red[i] += red[i + 8] + red[i + 16] + "
                      "red[i + 24];\n",
                      "    }\n", "    ucl::SyncThreads<WorkGroup, Local>();\n");
      for (int g = 0; g < heads; ++g) {
        absl::StrAppend(&c, "    d", g, " =");
        for (int i = 0; i < 8; ++i) {
          absl::StrAppend(&c, i == 0 ? " " : " + ", "red[red_base + buf + ",
                          g * 32 + i, "]");
        }
        absl::StrAppend(&c, ";\n");
      }
    }
    absl::StrAppend(&c, "    buf = ", heads * 32, " - buf;\n");
  }
  for (int g = 0; g < heads; ++g) {
    // ML Drift parses the arguments of `ucl::` calls with `<` / `>` as
    // brackets, so the comparisons stay outside `ucl::Init`.
    absl::StrAppend(
        &c, "    float4 p_", g, ";\n", "    {\n", "      float4 s = d", g,
        " + m_vec;\n", "      float m_new = max(m", g,
        ", max(max(s.x, s.y), max(s.z, s.w)));\n",
        "      float alpha = exp2((m", g, " - m_new) * 1.44269504f);\n");
    for (int i = 0; i < 4; ++i) {
      const std::string lane(1, kLane[i]);
      absl::StrAppend(&c, "      float p", i, " = (m_vec.", lane,
                      " >= ", thresh_str, ") ? exp2((s.", lane,
                      " - m_new) * 1.44269504f) : 0.0f;\n");
    }
    absl::StrAppend(&c, "      p_", g,
                    " = ucl::Init<float4>(p0, p1, p2, p3);\n", "      l", g,
                    " = l", g, " * alpha + p0 + p1 + p2 + p3;\n", "      m", g,
                    " = m_new;\n");
    for (int s = 0; s < spt; ++s) {
      absl::StrAppend(&c, "      acc", g, "_", s, " *= alpha;\n");
    }
    absl::StrAppend(&c, "    }\n");
  }
  if (has_cache) {
    absl::StrAppend(&c, "    if (full_cache_block) {\n");
    for (int s = 0; s < spt; ++s) {
      absl::StrAppend(
          &c, "      {\n", "        int sl = tid + ", s * 32, ";\n",
          "        float4 v0 = ucl::Convert<float4>(args.v_cache.Read(j_base + "
          "0, h_kv, sl));\n",
          "        float4 v1 = ucl::Convert<float4>(args.v_cache.Read(j_base + "
          "1, h_kv, sl));\n",
          "        float4 v2 = ucl::Convert<float4>(args.v_cache.Read(j_base + "
          "2, h_kv, sl));\n",
          "        float4 v3 = ucl::Convert<float4>(args.v_cache.Read(j_base + "
          "3, h_kv, sl));\n");
      for (int g = 0; g < heads; ++g) {
        absl::StrAppend(&c, "        acc", g, "_", s, " += p_", g,
                        ".x * v0 + p_", g, ".y * v1 + p_", g, ".z * v2 + p_", g,
                        ".w * v3;\n");
      }
      absl::StrAppend(&c, "      }\n");
    }
    absl::StrAppend(&c, "    } else {\n");
  }
  for (int i = 0; i < 4; ++i) {
    const std::string lane(1, kLane[i]);
    absl::StrAppend(&c, "    if (m_vec.", lane, " >= ", thresh_str, ") {\n",
                    "      int k_idx = j_base + ", i, ";\n");
    for (int s = 0; s < spt; ++s) {
      absl::StrAppend(&c, "      float4 v_", s, ";\n");
    }
    if (has_cache) {
      absl::StrAppend(&c, "      if (k_idx < args.cache_len) {\n");
      for (int s = 0; s < spt; ++s) {
        absl::StrAppend(&c, "        v_", s,
                        " = ucl::Convert<float4>(args.v_cache.Read(k_idx, "
                        "h_kv, tid + ",
                        s * 32, "));\n");
      }
      absl::StrAppend(&c, "      } else {\n");
      for (int s = 0; s < spt; ++s) {
        absl::StrAppend(&c, "        v_", s,
                        " = ucl::Convert<float4>(args.v.Read(k_idx - "
                        "args.cache_len, h_kv, tid + ",
                        s * 32, "));\n");
      }
      absl::StrAppend(&c, "      }\n");
    } else {
      for (int s = 0; s < spt; ++s) {
        absl::StrAppend(
            &c, "      v_", s,
            " = ucl::Convert<float4>(args.v.Read(k_idx, h_kv, tid + ", s * 32,
            "));\n");
      }
    }
    for (int g = 0; g < heads; ++g) {
      for (int s = 0; s < spt; ++s) {
        absl::StrAppend(&c, "      acc", g, "_", s, " += p_", g, ".", lane,
                        " * v_", s, ";\n");
      }
    }
    absl::StrAppend(&c, "    }\n");
  }
  if (has_cache) {
    absl::StrAppend(&c, "    }\n");
  }
  absl::StrAppend(&c, group_cache_lines ? "    }\n  }\n" : "  }\n");
  for (int g = 0; g < heads; ++g) {
    if (splits > 1) {
      for (int s = 0; s < spt; ++s) {
        absl::StrAppend(&c,
                        "  { args.partial_out::type lrt_wv = "
                        "ucl::Convert<args.partial_out::type>(acc",
                        g, "_", s, "); args.partial_out.Write(lrt_wv, part, ",
                        h_row_prefix, " + ", g, ", tid + ", s * 32, "); }\n");
      }
      absl::StrAppend(
          &c, "  if (tid == 0) {\n", "    float4 ml = ucl::Init<float4>(m", g,
          ", l", g, ", 0.0f, 0.0f);\n",
          "    args.partial_ml.Write(ucl::Convert<args.partial_ml::type>(ml), "
          "part, ",
          h_row_prefix, " + ", g, ", 0);\n", "  }\n");
      continue;
    }
    absl::StrAppend(&c, "  {\n", "    float inv_l = (l", g,
                    " > 0.0f) ? (1.0f / l", g, ") : 0.0f;\n",
                    "    int out_base = (h_q0 + ", g, ") * ", d_slices, ";\n");
    for (int s = 0; s < spt; ++s) {
      absl::StrAppend(&c, "    {\n", "      float4 o = acc", g, "_", s,
                      " * inv_l;\n");
      if (has_gate) {
        absl::StrAppend(&c,
                        "      o = o / (ucl::Init<float4>(1.0f) + "
                        "exp(-ucl::Convert<float4>(args.gate.Read(",
                        t_q_expr, ", B, out_base + tid + ", s * 32, "))));\n");
      }
      absl::StrAppend(
          &c,
          "      { args.out::type lrt_wv = "
          "ucl::Convert<args.out::type>(o); args.out.Write(lrt_wv, ",
          t_q_expr, ", B, out_base + tid + ", s * 32, "); }\n", "    }\n");
    }
    absl::StrAppend(&c, "  }\n");
  }
  absl::StrAppend(&c, "}\n");
  if (wave || wave16) ResolveWaveSimd(gpu_info, &c);
  return c;
}

// Whether `AddDecodeSdpaHead128` consumes `inline_q_prep` Q (raw
// `[1, B, 1, num_heads * D]` Q plus `q_norm`, `cos`, and `sin`) directly. Only
// that kernel fuses the Q-only RMSNorm + full-width RoPE; every other decode
// SDPA kernel needs Q materialized by `AddInlineQPrep` first.
bool FusesInlineQPrepInDecodeSdpaHead128(const ::ml_drift::GpuInfo& gpu_info,
                                         const GqaSdpaGateOperation& data,
                                         int seq_len, int d_slices) {
  if (seq_len != 1 || (d_slices != 32 && d_slices != 64 && d_slices != 128) ||
      data.rotary_dim != data.head_dim || data.has_gate) {
    return false;
  }
  // Like `use_decode_d128` in the decode SDPA dispatch, even when forced.
  if (!::ml_drift::IsValidWorkgroup(gpu_info, ::ml_drift::int3(32, 1, 1))) {
    return false;
  }
  // Inline Q-prep adds 3 storage buffers (`q_norm`, `cos`, `sin`) on top of
  // `q`, `k`, `v`, `mask`, optional `k_cache`/`v_cache`, and 1-2 outputs.
  // Fall back to `AddInlineQPrep` when the fused kernel would exceed WebGPU's
  // per-stage storage-buffer limit.
  const int fused_buffers = 7 + (data.has_cache ? 2 : 0) + 2;
  if (ExceedsWebGpuStorageBufferLimit(gpu_info, fused_buffers)) {
    return false;
  }
  if (const char* env = std::getenv("LRT_SDPA_DECODE");
      env != nullptr && *env != '\0') {
    return absl::string_view(env) == "d128";
  }
  // OpenCL Adreno and Mali route `head_dim >= 256` decode SDPA to
  // register-light `wg_wide` kernels rather than `AddDecodeSdpaHead128`.
  if (d_slices >= 64 && gpu_info.IsApiOpenCl() &&
      (gpu_info.IsAdreno() || gpu_info.IsMali())) {
    return false;
  }
  return SupportsDecodeSdpaHead128(gpu_info);
}

// Materializes `[batch, num_heads, seq_len, head_dim]` Q from `inline_q_prep`
// raw Q with one `d_slices`-thread workgroup per (token, head): a local-memory
// sum-of-squares reduction for the RMSNorm, then each thread scales its slice
// by `q_norm` and applies rotate-half RoPE to slices below `rotary_dim / 4`.
// Unlike `AddDecodeSdpaHead128`, it ignores `rope_proportion` and rotates every
// pair: the proportional RoPE tables hold `cos = 1, sin = 0` for the stationary
// pairs, so the result is the same.
MlDriftTensorHandle AddInlineQPrep(MlDriftBuildContext& ctx,
                                   const GqaSdpaGateOperation& data,
                                   const MlDriftTensorHandle& q_raw,
                                   const MlDriftTensorHandle& q_norm,
                                   const MlDriftTensorHandle& cos,
                                   const MlDriftTensorHandle& sin, int batch,
                                   int seq_len) {
  const int num_heads = data.num_heads;
  const int head_dim = data.head_dim;
  const int d_slices = head_dim / 4;
  const int rot_dim = (data.rotary_dim <= 0 || data.rotary_dim > head_dim)
                          ? head_dim
                          : data.rotary_dim;
  const int rot_slices = rot_dim / 4;
  const int half_rot = rot_dim / 8;
  auto q_out = ctx.gpu_model_builder->AddTensor(
      ml_drift::BHWC(batch, num_heads, seq_len, head_dim),
      q_raw.tensor_desc.GetDataType());
  auto op = std::make_unique<FixedWorkgroupOp>(
      ::ml_drift::int3(d_slices * seq_len * batch, num_heads, 1),
      ::ml_drift::int3(d_slices, 1, 1));
  op->AddSrcTensor("q_raw", q_raw.tensor_desc);
  op->AddSrcTensor("q_norm", q_norm.tensor_desc);
  op->AddSrcTensor("cos", cos.tensor_desc);
  op->AddSrcTensor("sin", sin.tensor_desc);
  op->AddDstTensor("q_out", q_out.tensor_desc);
  op->args_.AddFloat("inv_dim", 1.0f / static_cast<float>(head_dim));
  op->args_.AddFloat("eps", data.rms_norm_eps);
  std::string code = absl::StrCat(
      "MAIN_FUNCTION($0) {\n", "  int tid = ucl::GetLocalId<0>();\n",
      "  int linear_xb = ucl::GetGroupId<0>();\n",
      "  int t = linear_xb / args.q_out.Batch();\n",
      "  int B = linear_xb % args.q_out.Batch();\n",
      "  int h = ucl::GetGroupId<1>();\n", "  args.q_out.SetBatchRef(B);\n",
      "  int q_base = h * ", d_slices, ";\n", "  __local float red[", d_slices,
      "];\n",
      "  float4 x = "
      "ucl::Convert<float4>(args.q_raw.Read(t, B, q_base + tid));\n",
      "  red[tid] = dot(x, x);\n", "  ucl::SyncThreads<WorkGroup, Local>();\n");
  for (int offset = d_slices / 2; offset > 0; offset /= 2) {
    absl::StrAppend(&code, "  if (tid < ", offset, ") red[tid] += red[tid + ",
                    offset, "];\n",
                    "  ucl::SyncThreads<WorkGroup, Local>();\n");
  }
  absl::StrAppend(
      &code, "  float inv_rms = rsqrt(red[0] * args.inv_dim + args.eps);\n",
      "  float4 y = x * inv_rms * "
      "ucl::Convert<float4>(args.q_norm.Read(0, 0, tid));\n");
  if (half_rot > 0) {
    absl::StrAppend(
        &code, "  if (tid < ", rot_slices, ") {\n", "    int p = tid < ",
        half_rot, " ? tid + ", half_rot, " : tid - ", half_rot, ";\n",
        "    float4 xp = ucl::Convert<float4>(args.q_raw.Read(t, B, q_base + "
        "p)) * inv_rms * ucl::Convert<float4>(args.q_norm.Read(0, 0, p));\n",
        "    float4 c = ucl::Convert<float4>(args.cos.Read(t, 0, tid));\n",
        "    float4 sn = ucl::Convert<float4>(args.sin.Read(t, 0, tid));\n",
        "    if (tid < ", half_rot, ") {\n", "      y = y * c - xp * sn;\n",
        "    } else {\n", "      y = y * c + xp * sn;\n", "    }\n", "  }\n");
  }
  absl::StrAppend(&code,
                  "  { args.q_out::type w = ucl::Convert<args.q_out::type>(y); "
                  "args.q_out.Write(w, t, h, tid); }\n}\n");
  op->code_ = std::move(code);
  ctx.gpu_model_builder->AddGpuOperation({q_raw, q_norm, cos, sin}, {q_out},
                                         std::move(op), "gqa_q_prep_inline");
  return q_out;
}

// Apple Metal coalesced-W decode / small-batch verify SDPA for `kDCHWBC4` KV
// cache buffers (`d_slices` in {32, 64}, `seq_len` in `1..8`). Each 256-thread
// workgroup `(32, kSliceGroups, 1)` maps `lx = 0..31` across 32 consecutive
// cached keys (`256` contiguous bytes = 2 full 128 B cache lines per slice,
// 100% coalesced) and `ly = 0..kSliceGroups-1` across 8-slice chunks of
// `head_dim`. Every lane accumulates its own key's `p * v` directly across all
// 32-key blocks (using the linearity of online-softmax rescaling with a
// wave-uniform `alpha`), requiring zero `simd_sum` calls in the V loop and
// only one threadgroup barrier per 32 keys via double-buffered `tg_s`.
bool CanUseMetalCoalescedDecodeSdpa(const ::ml_drift::GpuInfo& gpu_info,
                                    const GqaSdpaGateOperation& data,
                                    const MlDriftTensorHandle& k_cache,
                                    const MlDriftTensorHandle& v_cache,
                                    int d_slices, int kv_len,
                                    bool inline_q_prep) {
  if (!gpu_info.IsApiMetal() || inline_q_prep || !data.has_cache) {
    return false;
  }
  // `simd_any` / `simd_max` / `simd_sum` assume each `ly` row of the
  // `(32, slice_groups, 1)` workgroup is exactly one 32-lane SIMD group.
  if (!SupportsExactWave32Shuffle(gpu_info)) {
    return false;
  }
  if (d_slices != 32 && d_slices != 64) {
    return false;
  }
  if (k_cache.tensor_desc.GetStorageType() !=
          ml_drift::TensorStorageType::kBuffer ||
      v_cache.tensor_desc.GetStorageType() !=
          ml_drift::TensorStorageType::kBuffer ||
      k_cache.tensor_desc.IsCC4Layout() || v_cache.tensor_desc.IsCC4Layout()) {
    return false;
  }
  const char* env = std::getenv("LRT_SDPA_DECODE_COALESCED");
  if (env != nullptr && absl::string_view(env) == "0") {
    return false;
  }
  const int slice_groups = d_slices / 8;
  if (!::ml_drift::IsValidWorkgroup(gpu_info,
                                    ::ml_drift::int3(32, slice_groups, 1))) {
    return false;
  }
  if (env != nullptr && absl::string_view(env) == "1") {
    return true;
  }
  return kv_len >= 64;
}

std::string GenerateMetalCoalescedDecodeSdpaCode(int d_slices, int heads,
                                                 int splits, bool has_gate,
                                                 bool q_is_fp16,
                                                 int seq_len = 1) {
  const int slice_groups = d_slices / 8;
  const std::string q_type = q_is_fp16 ? "half4" : "float4";
  const std::string t_q_expr = seq_len > 1 ? "t_q" : "0";
  const std::string h_row_prefix = seq_len > 1 ? "h_row0" : "h_q0";
  std::string c;
  absl::StrAppend(&c, "MAIN_FUNCTION($0) {\n",
                  "  int lx = ucl::GetLocalId<0>();\n",
                  "  int ly = ucl::GetLocalId<1>();\n",
                  "  int group_x = ucl::GetGroupId<0>();\n",
                  "  int part = group_x / args.k.Batch();\n",
                  "  int B = group_x % args.k.Batch();\n",
                  "  int h_q0 = ucl::GetGroupId<1>() * ", heads, ";\n",
                  "  int h_kv = h_q0 / args.gqa_ratio;\n");
  if (seq_len > 1) {
    absl::StrAppend(&c, "  int t_q = ucl::GetGroupId<2>();\n");
    if (splits > 1) {
      absl::StrAppend(&c, "  int h_row0 = t_q * args.num_heads + h_q0;\n");
    }
  }
  absl::StrAppend(&c, "  args.q.SetBatchRef(B);\n",
                  "  args.k.SetBatchRef(B);\n", "  args.v.SetBatchRef(B);\n",
                  "  args.k_cache.SetBatchRef(B);\n",
                  "  args.v_cache.SetBatchRef(B);\n",
                  "  args.mask.SetBatchRef(min(B, args.mask.Batch() - 1));\n");
  if (splits > 1) {
    absl::StrAppend(&c, "  args.partial_out.SetBatchRef(B);\n",
                    "  args.partial_ml.SetBatchRef(B);\n");
  }
  const int tg_buf_floats = heads * slice_groups * 32;
  absl::StrAppend(&c, "  threadgroup float tg_s[", 2 * tg_buf_floats, "];\n",
                  "  int sl_base = ly * 8;\n");
  for (int g = 0; g < heads; ++g) {
    for (int i = 0; i < 8; ++i) {
      absl::StrAppend(&c, "  ", q_type, " q", g, "_", i, " = ucl::Convert<",
                      q_type, ">(ucl::Convert<float4>(args.q.Read(", t_q_expr,
                      ", h_q0 + ", g, ", sl_base + ", i, ")) * args.scale);\n",
                      "  float4 acc", g, "_", i,
                      " = ucl::Init<float4>(0.0f);\n");
    }
    absl::StrAppend(&c, "  float m", g, " = -1e30f;\n", "  float l", g,
                    " = 0.0f;\n");
  }
  absl::StrAppend(&c, "  int buf = 0;\n",
                  "  for (int blk = ", splits > 1 ? "part" : "0",
                  "; blk < args.num_k32; blk += ", splits, ") {\n",
                  "    int j0 = blk * 32;\n", "    int j = j0 + lx;\n",
                  "    float m_val = -1e30f;\n", "    if (j < args.kv_len) {\n",
                  "      float4 mv = ucl::Convert<float4>(args.mask.Read(",
                  t_q_expr, ", 0, j >> 2));\n", "      int mc = j & 3;\n",
                  "      m_val = (mc == 0) ? mv.x : ((mc == 1) ? mv.y : ((mc "
                  "== 2) ? mv.z : mv.w));\n",
                  "    }\n", "    if (!simd_any(m_val >= -8000.0f)) {\n",
                  "      continue;\n", "    }\n",
                  "    bool active = (m_val >= -8000.0f);\n",
                  "    bool full_cache = (j0 + 31 < args.cache_len);\n");
  for (int g = 0; g < heads; ++g) {
    absl::StrAppend(&c, "    float d", g, " = 0.0f;\n");
  }
  absl::StrAppend(&c, "    if (full_cache) {\n", "      if (active) {\n");
  for (int i = 0; i < 8; ++i) {
    absl::StrAppend(&c, "        float4 kv", i,
                    " = ucl::Convert<float4>(args.k_cache.Read(j, h_kv, "
                    "sl_base + ",
                    i, "));\n");
    for (int g = 0; g < heads; ++g) {
      absl::StrAppend(&c, "        d", g, " += dot(ucl::Convert<float4>(q", g,
                      "_", i, "), kv", i, ");\n");
    }
  }
  absl::StrAppend(&c, "      }\n", "    } else if (active) {\n",
                  "      if (j < args.cache_len) {\n");
  for (int i = 0; i < 8; ++i) {
    absl::StrAppend(&c, "        float4 kv", i,
                    " = ucl::Convert<float4>(args.k_cache.Read(j, h_kv, "
                    "sl_base + ",
                    i, "));\n");
    for (int g = 0; g < heads; ++g) {
      absl::StrAppend(&c, "        d", g, " += dot(ucl::Convert<float4>(q", g,
                      "_", i, "), kv", i, ");\n");
    }
  }
  absl::StrAppend(&c, "      } else {\n",
                  "        int k_rem = j - args.cache_len;\n");
  for (int i = 0; i < 8; ++i) {
    absl::StrAppend(&c, "        float4 kv", i,
                    " = ucl::Convert<float4>(args.k.Read(k_rem, h_kv, "
                    "sl_base + ",
                    i, "));\n");
    for (int g = 0; g < heads; ++g) {
      absl::StrAppend(&c, "        d", g, " += dot(ucl::Convert<float4>(q", g,
                      "_", i, "), kv", i, ");\n");
    }
  }
  absl::StrAppend(&c, "      }\n", "    }\n", "    int boff = buf * ",
                  tg_buf_floats, ";\n");
  for (int g = 0; g < heads; ++g) {
    absl::StrAppend(&c, "    tg_s[boff + (", g * slice_groups,
                    " + ly) * 32 + lx] = d", g, ";\n");
  }
  absl::StrAppend(&c, "    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
  for (int g = 0; g < heads; ++g) {
    absl::StrAppend(&c, "    float sum_d", g, " = ");
    for (int sg = 0; sg < slice_groups; ++sg) {
      absl::StrAppend(&c, sg == 0 ? "" : " + ", "tg_s[boff + ",
                      (g * slice_groups + sg) * 32, " + lx]");
    }
    absl::StrAppend(&c, ";\n", "    float s", g, " = active ? (sum_d", g,
                    " + m_val) : -1e30f;\n", "    float m_new", g, " = max(m",
                    g, ", simd_max(s", g, "));\n", "    float alpha", g,
                    " = exp2((m", g, " - m_new", g, ") * 1.44269504f);\n",
                    "    float p", g, " = active ? exp2((s", g, " - m_new", g,
                    ") * 1.44269504f) : 0.0f;\n", "    l", g, " = l", g,
                    " * alpha", g, " + simd_sum(p", g, ");\n", "    m", g,
                    " = m_new", g, ";\n");
    for (int i = 0; i < 8; ++i) {
      absl::StrAppend(&c, "    acc", g, "_", i, " *= alpha", g, ";\n");
    }
  }
  absl::StrAppend(&c, "    if (full_cache) {\n", "      if (active) {\n");
  for (int i = 0; i < 8; ++i) {
    absl::StrAppend(&c, "        float4 vv", i,
                    " = ucl::Convert<float4>(args.v_cache.Read(j, h_kv, "
                    "sl_base + ",
                    i, "));\n");
    for (int g = 0; g < heads; ++g) {
      absl::StrAppend(&c, "        acc", g, "_", i, " = fma(float4(p", g,
                      "), vv", i, ", acc", g, "_", i, ");\n");
    }
  }
  absl::StrAppend(&c, "      }\n", "    } else if (active) {\n",
                  "      if (j < args.cache_len) {\n");
  for (int i = 0; i < 8; ++i) {
    absl::StrAppend(&c, "        float4 vv", i,
                    " = ucl::Convert<float4>(args.v_cache.Read(j, h_kv, "
                    "sl_base + ",
                    i, "));\n");
    for (int g = 0; g < heads; ++g) {
      absl::StrAppend(&c, "        acc", g, "_", i, " = fma(float4(p", g,
                      "), vv", i, ", acc", g, "_", i, ");\n");
    }
  }
  absl::StrAppend(&c, "      } else {\n",
                  "        int v_rem = j - args.cache_len;\n");
  for (int i = 0; i < 8; ++i) {
    absl::StrAppend(&c, "        float4 vv", i,
                    " = ucl::Convert<float4>(args.v.Read(v_rem, h_kv, "
                    "sl_base + ",
                    i, "));\n");
    for (int g = 0; g < heads; ++g) {
      absl::StrAppend(&c, "        acc", g, "_", i, " = fma(float4(p", g,
                      "), vv", i, ", acc", g, "_", i, ");\n");
    }
  }
  absl::StrAppend(&c, "      }\n", "    }\n", "    buf ^= 1;\n", "  }\n");
  for (int g = 0; g < heads; ++g) {
    if (splits > 1) {
      for (int i = 0; i < 8; ++i) {
        absl::StrAppend(
            &c, "  {\n", "    float4 red", g, "_", i, " = simd_sum(acc", g, "_",
            i, ");\n", "    if (lx == 0) {\n",
            "      args.partial_out::type lrt_wv = "
            "ucl::Convert<args.partial_out::type>(red",
            g, "_", i, ");\n", "      args.partial_out.Write(lrt_wv, part, ",
            h_row_prefix, " + ", g, ", sl_base + ", i, ");\n", "    }\n",
            "  }\n");
      }
      absl::StrAppend(&c, "  if (ly == 0 && lx == 0) {\n",
                      "    float4 ml = ucl::Init<float4>(m", g, ", l", g,
                      ", 0.0f, 0.0f);\n",
                      "    { args.partial_ml::type lrt_ml = "
                      "ucl::Convert<args.partial_ml::type>(ml); "
                      "args.partial_ml.Write(lrt_ml, part, ",
                      h_row_prefix, " + ", g, ", 0); }\n", "  }\n");
    } else {
      absl::StrAppend(&c, "  {\n", "    float inv_l = (l", g,
                      " > 0.0f) ? (1.0f / l", g, ") : 0.0f;\n",
                      "    int out_base = (h_q0 + ", g, ") * ", d_slices,
                      ";\n");
      for (int i = 0; i < 8; ++i) {
        absl::StrAppend(&c, "    {\n", "      float4 o = simd_sum(acc", g, "_",
                        i, ") * inv_l;\n", "      if (lx == 0) {\n");
        if (has_gate) {
          absl::StrAppend(&c,
                          "        o = o / (ucl::Init<float4>(1.0f) + "
                          "exp(-ucl::Convert<float4>(args.gate.Read(",
                          t_q_expr, ", B, out_base + sl_base + ", i, "))));\n");
        }
        absl::StrAppend(&c,
                        "        args.out::type lrt_wv = "
                        "ucl::Convert<args.out::type>(o);\n",
                        "        args.out.Write(lrt_wv, ", t_q_expr,
                        ", B, out_base + sl_base + ", i, ");\n", "      }\n",
                        "    }\n");
      }
      absl::StrAppend(&c, "  }\n");
    }
  }
  absl::StrAppend(&c, "}\n");
  return c;
}

// Adds the pass that merges the `splits` partial online-softmax results
// (`partial_out`, `partial_ml`) of every head of a split-KV decode SDPA into
// `out`, applying the optional sigmoid output `gate`.
absl::Status AddDecodeSdpaSplitKvReduce(MlDriftBuildContext& ctx,
                                        const GqaSdpaGateOperation& data,
                                        const MlDriftTensorHandle& partial_out,
                                        const MlDriftTensorHandle& partial_ml,
                                        const MlDriftTensorHandle& gate,
                                        const MlDriftTensorHandle& out,
                                        int batch, int d_slices, int splits,
                                        int seq_len = 1) {
  const ::ml_drift::GpuInfo& gpu_info = ctx.gpu_model_builder->gpu_info();
  const int num_heads = data.num_heads;
  const int wg_x =
      (d_slices >= 64 &&
       ::ml_drift::IsValidWorkgroup(gpu_info, ::ml_drift::int3(d_slices, 1, 1)))
          ? d_slices
          : 32;
  const int spt = d_slices / wg_x;
  const std::string t_q_expr = seq_len > 1 ? "t_q" : "0";
  const std::string h_row_expr = seq_len > 1 ? "h_row" : "h_q";
  // When `splits >= 16`, parallelize the split reduction across `wg_y` rows in
  // the workgroup (each row reduces `ceil(splits / wg_y)` splits, then merges
  // `wg_y` partials in `__local` memory), cutting serial loop latency up to 8x
  // while keeping `__local` memory <= 10 KiB (fitting WebGPU's 16 KiB minimum).
  int wg_y = 1;
  if (splits >= 16) {
    for (int cand : {8, 4, 2}) {
      const int smem_bytes = cand * (wg_x * spt * 16 + 8);
      if (cand <= splits / 2 && smem_bytes <= 10240 &&
          ::ml_drift::IsValidWorkgroup(gpu_info,
                                       ::ml_drift::int3(wg_x, cand, 1))) {
        wg_y = cand;
        break;
      }
    }
  }
  LRT_TENSOR_RETURN_IF_ERROR(CheckGridProductFitsInt(
      "GqaSdpaGate", "decode_split_kv_reduce x", wg_x, batch));
  LRT_TENSOR_RETURN_IF_ERROR(CheckGridProductFitsInt(
      "GqaSdpaGate", "decode_split_kv_reduce y", num_heads, wg_y));
  auto reduce_op = std::make_unique<FixedWorkgroupOp>(
      ::ml_drift::int3(wg_x * batch, num_heads * wg_y, seq_len),
      ::ml_drift::int3(wg_x, wg_y, 1));
  std::vector<MlDriftTensorHandle> reduce_srcs = {partial_out, partial_ml};
  reduce_op->AddSrcTensor("partial_out", partial_out.tensor_desc);
  reduce_op->AddSrcTensor("partial_ml", partial_ml.tensor_desc);
  if (data.has_gate) {
    reduce_op->AddSrcTensor("gate", gate.tensor_desc);
    reduce_srcs.push_back(gate);
  }
  reduce_op->AddDstTensor("out", out.tensor_desc);
  if (seq_len > 1) {
    reduce_op->args_.AddInt("num_heads", num_heads);
  }
  std::string reduce_code;
  if (gpu_info.IsApiOpenCl()) {
    absl::StrAppend(&reduce_code, "__attribute__((reqd_work_group_size(", wg_x,
                    ", ", wg_y, ", 1)))\n");
  }
  absl::StrAppend(&reduce_code,
                  "MAIN_FUNCTION($0) {\n"
                  "  int B = ucl::GetGroupId<0>();\n"
                  "  int h_q = ucl::GetGroupId<1>();\n"
                  "  int tid = ucl::GetLocalId<0>();\n");
  if (wg_y > 1) {
    absl::StrAppend(&reduce_code, "  int ly = ucl::GetLocalId<1>();\n");
  }
  if (seq_len > 1) {
    absl::StrAppend(&reduce_code,
                    "  int t_q = ucl::GetGroupId<2>();\n"
                    "  int h_row = t_q * args.num_heads + h_q;\n");
  }
  absl::StrAppend(&reduce_code,
                  "  args.partial_out.SetBatchRef(B);\n"
                  "  args.partial_ml.SetBatchRef(B);\n");
  for (int s = 0; s < spt; ++s) {
    absl::StrAppend(&reduce_code, "  float4 acc_", s,
                    " = ucl::Init<float4>(0.0f);\n");
  }
  absl::StrAppend(&reduce_code,
                  "  float m_i = -1e30f;\n"
                  "  float l_i = 0.0f;\n"
                  "  for (int part = ",
                  wg_y > 1 ? "ly" : "0", "; part < ", splits,
                  "; part += ", wg_y,
                  ") {\n"
                  "    float4 ml = "
                  "ucl::Convert<float4>(args.partial_ml.Read(part, ",
                  h_row_expr,
                  ", 0));\n"
                  "    if (ml.y <= 0.0f) {\n"
                  "      continue;\n"
                  "    }\n"
                  "    float m_new = max(m_i, ml.x);\n"
                  "    float alpha = exp2((m_i - m_new) * 1.44269504f);\n"
                  "    float beta = exp2((ml.x - m_new) * 1.44269504f);\n");
  for (int s = 0; s < spt; ++s) {
    absl::StrAppend(&reduce_code, "    float4 p_", s,
                    " = ucl::Convert<float4>(args.partial_out.Read(part, ",
                    h_row_expr, ", tid + ", s * wg_x, "));\n", "    acc_", s,
                    " = acc_", s, " * alpha + p_", s, " * beta;\n");
  }
  absl::StrAppend(&reduce_code,
                  "    l_i = l_i * alpha + ml.y * beta;\n"
                  "    m_i = m_new;\n"
                  "  }\n");
  if (wg_y > 1) {
    absl::StrAppend(&reduce_code, "  __local float4 sh_acc[", wg_y * wg_x * spt,
                    "];\n", "  __local float sh_m[", wg_y, "];\n",
                    "  __local float sh_l[", wg_y, "];\n");
    for (int s = 0; s < spt; ++s) {
      absl::StrAppend(&reduce_code, "  sh_acc[(ly * ", spt, " + ", s, ") * ",
                      wg_x, " + tid] = acc_", s, ";\n");
    }
    absl::StrAppend(&reduce_code,
                    "  if (tid == 0) {\n"
                    "    sh_m[ly] = m_i;\n"
                    "    sh_l[ly] = l_i;\n"
                    "  }\n"
                    "  ucl::SyncThreads<WorkGroup, Local>();\n"
                    "  if (ly != 0) {\n"
                    "    return;\n"
                    "  }\n");
    for (int s = 0; s < spt; ++s) {
      absl::StrAppend(&reduce_code, "  acc_", s,
                      " = ucl::Init<float4>(0.0f);\n");
    }
    absl::StrAppend(&reduce_code,
                    "  m_i = -1e30f;\n"
                    "  l_i = 0.0f;\n"
                    "  for (int y = 0; y < ",
                    wg_y,
                    "; ++y) {\n"
                    "    float ly_l = sh_l[y];\n"
                    "    if (ly_l <= 0.0f) {\n"
                    "      continue;\n"
                    "    }\n"
                    "    float ly_m = sh_m[y];\n"
                    "    float m_new = max(m_i, ly_m);\n"
                    "    float alpha = exp2((m_i - m_new) * 1.44269504f);\n"
                    "    float beta = exp2((ly_m - m_new) * 1.44269504f);\n");
    for (int s = 0; s < spt; ++s) {
      absl::StrAppend(&reduce_code, "    acc_", s, " = acc_", s,
                      " * alpha + sh_acc[(y * ", spt, " + ", s, ") * ", wg_x,
                      " + tid] * beta;\n");
    }
    absl::StrAppend(&reduce_code,
                    "    l_i = l_i * alpha + ly_l * beta;\n"
                    "    m_i = m_new;\n"
                    "  }\n");
  }
  absl::StrAppend(&reduce_code,
                  "  float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;\n"
                  "  int out_base = h_q * ",
                  d_slices, ";\n");
  for (int s = 0; s < spt; ++s) {
    absl::StrAppend(&reduce_code, "  {\n", "    float4 out0 = acc_", s,
                    " * inv_l;\n");
    if (data.has_gate) {
      absl::StrAppend(&reduce_code,
                      "    out0 = out0 / (ucl::Init<float4>(1.0f) + "
                      "exp(-ucl::Convert<float4>(args.gate.Read(",
                      t_q_expr, ", B, out_base + tid + ", s * wg_x, "))));\n");
    }
    absl::StrAppend(&reduce_code,
                    "    { args.out::type lrt_wv = "
                    "ucl::Convert<args.out::type>(out0); args.out.Write(lrt_wv,"
                    " ",
                    t_q_expr, ", B, out_base + tid + ", s * wg_x,
                    "); }\n  }\n");
  }
  absl::StrAppend(&reduce_code, "}\n");
  reduce_op->code_ = std::move(reduce_code);
  ctx.gpu_model_builder->AddGpuOperation(
      reduce_srcs, {out}, std::move(reduce_op), "gqa_sdpa_reduce_kv_d128");
  return absl::OkStatus();
}

// Adds the Apple Metal coalesced-W decode SDPA
// (`GenerateMetalCoalescedDecodeSdpaCode`) and, for more than one KV split,
// the pass that merges the splits of every head.
absl::Status AddMetalCoalescedDecodeSdpa(
    MlDriftBuildContext& ctx, const GqaSdpaGateOperation& data,
    const MlDriftTensorHandle& q, const MlDriftTensorHandle& k,
    const MlDriftTensorHandle& v, const MlDriftTensorHandle& k_cache,
    const MlDriftTensorHandle& v_cache, const MlDriftTensorHandle& mask,
    const MlDriftTensorHandle& gate, const MlDriftTensorHandle& out, int batch,
    int cache_len, int kv_len, int d_slices, int seq_len = 1) {
  const ::ml_drift::GpuInfo& gpu_info = ctx.gpu_model_builder->gpu_info();
  const int num_heads = data.num_heads;
  const int gqa_ratio = num_heads / data.num_kv_heads;
  const int slice_groups = d_slices / 8;
  int heads = (gqa_ratio >= 8 && gqa_ratio % 4 == 0)
                  ? 4
                  : ((gqa_ratio % 2 == 0) ? 2 : 1);
  if (const char* group_env = std::getenv("LRT_SDPA_DECODE_GROUP")) {
    int val = 0;
    if (absl::string_view(group_env) == "0") {
      heads = 1;
    } else if (absl::SimpleAtoi(group_env, &val) && val >= 1 &&
               gqa_ratio % val == 0 && val <= 8) {
      heads = val;
    }
  }
  const int head_groups = num_heads / heads;
  const int num_k32 = ml_drift::DivideRoundUp(kv_len, 32);
  int splits = 1;
  if (const char* env = std::getenv("LRT_SDPA_DECODE_SPLITS")) {
    int val = 0;
    if (absl::SimpleAtoi(env, &val) && val >= 1) {
      splits = std::clamp(val, 1, std::max(1, num_k32));
    }
  } else {
    LRT_TENSOR_RETURN_IF_ERROR(CheckGridProductFitsInt(
        "GqaSdpaGate", "decode_metal_coalesced heads", num_heads, seq_len));
    const int target_wgs = std::max(64, gpu_info.GetComputeUnitsCount() * 2);
    const int total_groups = std::max(1, head_groups * seq_len);
    const int target_splits = (target_wgs + total_groups - 1) / total_groups;
    const int max_splits = std::clamp(num_k32 / 2, 1, 16);
    splits = std::clamp(std::max(num_k32 / 4, target_splits), 1, max_splits);
  }
  LRT_TENSOR_RETURN_IF_ERROR(CheckGridProductFitsInt(
      "GqaSdpaGate", "decode_metal_coalesced x", 32, splits, batch));
  const int head_dim = data.head_dim;
  std::vector<MlDriftTensorHandle> srcs = {q, k, v, k_cache, v_cache, mask};
  auto op = std::make_unique<FixedWorkgroupOp>(
      ::ml_drift::int3(32 * splits * batch, slice_groups * head_groups,
                       seq_len),
      ::ml_drift::int3(32, slice_groups, 1));
  op->AddSrcTensor("q", q.tensor_desc);
  op->AddSrcTensor("k", k.tensor_desc);
  op->AddSrcTensor("v", v.tensor_desc);
  op->AddSrcTensor("k_cache", k_cache.tensor_desc);
  op->AddSrcTensor("v_cache", v_cache.tensor_desc);
  op->AddSrcTensor("mask", mask.tensor_desc);
  op->args_.AddInt("cache_len", cache_len);
  op->args_.AddInt("kv_len", kv_len);
  op->args_.AddInt("num_k32", num_k32);
  op->args_.AddInt("gqa_ratio", gqa_ratio);
  if (seq_len > 1 && splits > 1) {
    op->args_.AddInt("num_heads", num_heads);
  }
  op->args_.AddFloat("scale", data.scale);
  op->code_ = GenerateMetalCoalescedDecodeSdpaCode(
      d_slices, heads, splits, data.has_gate && splits == 1,
      q.tensor_desc.GetDataType() == ml_drift::DataType::kFloat16, seq_len);
  if (seq_len == 1) {
    RecordDecodeParameters(ctx, splits, heads, 32 * slice_groups);
  }
  RecordSdpaDecision(ctx, seq_len == 1 ? "decode_metal_coalesced"
                                       : "verify_metal_coalesced");
  if (splits == 1) {
    if (data.has_gate) {
      op->AddSrcTensor("gate", gate.tensor_desc);
      srcs.push_back(gate);
    }
    op->AddDstTensor("out", out.tensor_desc);
    ctx.gpu_model_builder->AddGpuOperation(srcs, {out}, std::move(op),
                                           "gqa_sdpa_decode_metal_coalesced");
    return absl::OkStatus();
  }
  auto partial_out = ctx.gpu_model_builder->AddTensor(
      ml_drift::BHWC(batch, num_heads * seq_len, splits, head_dim),
      ml_drift::DataType::kFloat32);
  auto partial_ml = ctx.gpu_model_builder->AddTensor(
      ml_drift::BHWC(batch, num_heads * seq_len, splits, 4),
      ml_drift::DataType::kFloat32);
  op->AddDstTensor("partial_out", partial_out.tensor_desc);
  op->AddDstTensor("partial_ml", partial_ml.tensor_desc);
  ctx.gpu_model_builder->AddGpuOperation(
      srcs, {partial_out, partial_ml}, std::move(op),
      "gqa_sdpa_split_kv_metal_coalesced");

  return AddDecodeSdpaSplitKvReduce(ctx, data, partial_out, partial_ml, gate,
                                    out, batch, d_slices, splits, seq_len);
}

// Adds the 32-lane decode SDPA (`GenerateDecodeSdpaHead128Code`) for
// `d_slices` in {32, 64, 128} (single-token decode and small-batch `W=2..8`
// speculative verify) and, for more than one KV split, the pass that merges
// the splits of every head.
absl::Status AddDecodeSdpaHead128(
    MlDriftBuildContext& ctx, const GqaSdpaGateOperation& data,
    const MlDriftTensorHandle& q, const MlDriftTensorHandle& k,
    const MlDriftTensorHandle& v, const MlDriftTensorHandle& k_cache,
    const MlDriftTensorHandle& v_cache, const MlDriftTensorHandle& mask,
    const MlDriftTensorHandle& gate, const MlDriftTensorHandle& out, int batch,
    int cache_len, int kv_len, int d_slices, bool inline_q_prep = false,
    const MlDriftTensorHandle* q_norm = nullptr,
    const MlDriftTensorHandle* cos = nullptr,
    const MlDriftTensorHandle* sin = nullptr, int seq_len = 1) {
  const ::ml_drift::GpuInfo& gpu_info = ctx.gpu_model_builder->gpu_info();
  const int num_heads = data.num_heads;
  const int gqa_ratio = num_heads / data.num_kv_heads;
  const int spt = d_slices / 32;
  if (CanUseMetalCoalescedDecodeSdpa(gpu_info, data, k_cache, v_cache, d_slices,
                                     kv_len, inline_q_prep)) {
    return AddMetalCoalescedDecodeSdpa(ctx, data, q, k, v, k_cache, v_cache,
                                       mask, gate, out, batch, cache_len,
                                       kv_len, d_slices, seq_len);
  }
  const char* opt_env = std::getenv("LRT_SDPA_DECODE_OPT");
  const bool opt_enabled =
      !(opt_env != nullptr && absl::string_view(opt_env) == "0");
  const bool desktop_opencl =
      gpu_info.IsApiOpenCl() && !gpu_info.IsAdreno() && !gpu_info.IsMali();
  const char* group_env = std::getenv("LRT_SDPA_DECODE_GROUP");
  int heads = 1;
  if (group_env != nullptr && absl::string_view(group_env) == "0") {
    heads = 1;
  } else {
    int custom_heads = 0;
    if (group_env != nullptr && absl::SimpleAtoi(group_env, &custom_heads) &&
        custom_heads >= 1 && custom_heads <= 8 &&
        gqa_ratio % custom_heads == 0) {
      heads = custom_heads;
    } else {
      int max_heads = 2;
      if (gpu_info.IsApiMetal() && d_slices == 64) {
        max_heads = 4;
      } else if (opt_enabled && desktop_opencl && !inline_q_prep &&
                 (d_slices < 64 ||
                  (d_slices == 64 && !gpu_info.IsIntel() &&
                   !(gpu_info.IsAMD() && gpu_info.amd_info.IsXclipse())))) {
        max_heads = 8;
      } else if (d_slices == 64 && seq_len >= 2 &&
                 UseWaveDecodeSdpa(gpu_info)) {
        max_heads = 4;
      } else {
        max_heads = (d_slices >= 64 ? 2 : std::max(1, 8 / spt));
      }
      for (int h = std::min(gqa_ratio, max_heads); h >= 1; --h) {
        if (gqa_ratio % h == 0) {
          heads = h;
          break;
        }
      }
    }
  }
  LRT_TENSOR_RETURN_IF_ERROR(CheckGridProductFitsInt(
      "GqaSdpaGate", "decode_d128 heads", num_heads, seq_len));
  const int head_groups = num_heads / heads;
  const int splits = DecodeSdpaHead128Splits(kv_len, head_groups * seq_len,
                                             gpu_info, opt_enabled);
  const bool wave = UseWaveDecodeSdpa(gpu_info);
  const bool wave16 = !wave && UseWave16IntelDecodeSdpa(gpu_info);
  const float mask_skip_thresh = opt_enabled ? -8000.0f : -1e4f;
  if (int64_t{kv_len} + 3 > std::numeric_limits<int>::max()) {
    return absl::InvalidArgumentError(
        absl::StrCat("GqaSdpaGate kv_len overflows block count: ", kv_len));
  }
  const int num_blocks = ml_drift::DivideRoundUp(kv_len, 4);
  const int blocks_per_part = (num_blocks + splits - 1) / splits;
  const int head_dim = data.head_dim;
  const int total_y_groups = head_groups;
  int y_groups_per_wg = DecodeSdpaHead128GroupsPerWorkgroup(
      gpu_info, wave || wave16, total_y_groups);
  while (y_groups_per_wg > 1 &&
         !::ml_drift::IsValidWorkgroup(
             gpu_info, ::ml_drift::int3(32, y_groups_per_wg, 1))) {
    --y_groups_per_wg;
  }
  if (!::ml_drift::IsValidWorkgroup(gpu_info,
                                    ::ml_drift::int3(32, y_groups_per_wg, 1))) {
    return absl::UnimplementedError(
        "DecodeSdpaHead128 workgroup exceeds device limits");
  }
  LRT_TENSOR_RETURN_IF_ERROR(CheckGridProductFitsInt(
      "GqaSdpaGate", "decode_d128 x", 32, splits, batch));

  std::vector<MlDriftTensorHandle> srcs = {q, k, v};
  auto op = std::make_unique<FixedWorkgroupOp>(
      ::ml_drift::int3(32 * splits * batch, total_y_groups, seq_len),
      ::ml_drift::int3(32, y_groups_per_wg, 1));
  op->AddSrcTensor("q", q.tensor_desc);
  op->AddSrcTensor("k", k.tensor_desc);
  op->AddSrcTensor("v", v.tensor_desc);
  if (data.has_cache) {
    op->AddSrcTensor("k_cache", k_cache.tensor_desc);
    op->AddSrcTensor("v_cache", v_cache.tensor_desc);
    srcs.push_back(k_cache);
    srcs.push_back(v_cache);
  }
  op->AddSrcTensor("mask", mask.tensor_desc);
  srcs.push_back(mask);
  int active_rot_slices = 0;
  if (inline_q_prep) {
    op->AddSrcTensor("q_norm", q_norm->tensor_desc);
    op->AddSrcTensor("cos", cos->tensor_desc);
    op->AddSrcTensor("sin", sin->tensor_desc);
    srcs.push_back(*q_norm);
    srcs.push_back(*cos);
    srcs.push_back(*sin);
    op->args_.AddFloat("q_inv_dim", 1.0f / static_cast<float>(head_dim));
    op->args_.AddFloat("q_eps", data.rms_norm_eps);
    const int half = head_dim / 2;
    const int rope_angles =
        data.rope_proportion >= 1.0f
            ? half
            : (data.rope_proportion > 0.0f
                   ? static_cast<int>(data.rope_proportion *
                                      static_cast<float>(half))
                   : 0);
    active_rot_slices = (rope_angles + 3) / 4;
  }
  op->args_.AddInt("cache_len", cache_len);
  op->args_.AddInt("kv_len", kv_len);
  op->args_.AddInt("num_blocks", num_blocks);
  op->args_.AddInt("blocks_per_part", blocks_per_part);
  op->args_.AddInt("gqa_ratio", gqa_ratio);
  if (seq_len > 1 && splits > 1) {
    op->args_.AddInt("num_heads", num_heads);
  }
  op->args_.AddFloat("scale", data.scale);
  op->code_ = GenerateDecodeSdpaHead128Code(
      gpu_info, d_slices, heads, splits, wave, wave16, y_groups_per_wg,
      data.has_cache, data.has_gate && splits == 1, inline_q_prep,
      active_rot_slices, seq_len, mask_skip_thresh);
  if (seq_len == 1) {
    RecordDecodeParameters(ctx, splits, heads, 32 * y_groups_per_wg);
  }
  RecordSdpaDecision(ctx, seq_len == 1 ? "decode_d128" : "verify_d128");
  if (splits == 1) {
    if (data.has_gate) {
      op->AddSrcTensor("gate", gate.tensor_desc);
      srcs.push_back(gate);
    }
    op->AddDstTensor("out", out.tensor_desc);
    ctx.gpu_model_builder->AddGpuOperation(srcs, {out}, std::move(op),
                                           "gqa_sdpa_decode_d128");
    return absl::OkStatus();
  }

  auto partial_out = ctx.gpu_model_builder->AddTensor(
      ml_drift::BHWC(batch, num_heads * seq_len, splits, head_dim),
      ml_drift::DataType::kFloat32);
  auto partial_ml = ctx.gpu_model_builder->AddTensor(
      ml_drift::BHWC(batch, num_heads * seq_len, splits, 4),
      ml_drift::DataType::kFloat32);
  op->AddDstTensor("partial_out", partial_out.tensor_desc);
  op->AddDstTensor("partial_ml", partial_ml.tensor_desc);
  ctx.gpu_model_builder->AddGpuOperation(
      srcs, {partial_out, partial_ml}, std::move(op), "gqa_sdpa_split_kv_d128");

  return AddDecodeSdpaSplitKvReduce(ctx, data, partial_out, partial_ml, gate,
                                    out, batch, d_slices, splits, seq_len);
}

// Returns an `InvalidArgumentError` unless the BHWC shape of `tensor` covers
// the `[min_b, min_h, min_w, min_slices * 4]` ranges that the kernels of
// `op_name` index (channels in whole 4-channel slices).
absl::Status CheckMinBhwcShape(absl::string_view op_name,
                               absl::string_view tensor_name,
                               const MlDriftTensorHandle& tensor, int64_t min_b,
                               int64_t min_h, int64_t min_w,
                               int64_t min_slices) {
  const ::ml_drift::BHWC shape = tensor.tensor_desc.GetBHWCShape();
  if (shape.b < min_b || shape.h < min_h || shape.w < min_w || shape.c < 0 ||
      ::ml_drift::DivideRoundUp(shape.c, 4) < min_slices) {
    return absl::InvalidArgumentError(absl::StrCat(
        op_name, " ", tensor_name, " has BHWC shape [", shape.b, ", ", shape.h,
        ", ", shape.w, ", ", shape.c, "], expected at least [", min_b, ", ",
        min_h, ", ", min_w, ", ", min_slices * 4, "]"));
  }
  return absl::OkStatus();
}

bool SupportsDecodeSdpaWgWide(const ::ml_drift::GpuInfo& gpu_info,
                              int d_slices) {
  if (d_slices != 64 && d_slices != 128) return false;
  if (!gpu_info.IsApiOpenCl()) return false;
  if (!gpu_info.IsAdreno() && !gpu_info.IsMali()) return false;
  return d_slices <= gpu_info.GetMaxWorkGroupSizeForX() &&
         d_slices <= gpu_info.GetMaxWorkGroupTotalSize();
}

int DecodeSdpaWgWideSplits(int kv_len, int head_groups, int heads) {
  if (const char* env = std::getenv("LRT_SDPA_DECODE_SPLITS")) {
    int value = 0;
    if (absl::SimpleAtoi(env, &value) && value >= 1 && value <= 64) {
      return value;
    }
  }
  const int safe_groups = std::max(1, head_groups);
  // With 4 grouped query heads (`head_groups == 2` on 8-head Gemma 4), keeping
  // at least 32 keys per split gives 16 splits (32 workgroups) on 512-token
  // sliding-window layers, avoiding 16-workgroup wave quantization on 12-CU
  // Adreno 840. With <= 2 grouped heads (`head_groups >= 4`), 64 keys/split
  // already reaches 32 workgroups with fewer reduction passes.
  const int min_keys_per_split = heads >= 4 ? 32 : 64;
  const int target_splits = (32 + safe_groups - 1) / safe_groups;
  const int max_splits = std::clamp(kv_len / min_keys_per_split, 1, 16);
  return std::clamp(std::max(kv_len / 128, target_splits), 1, max_splits);
}

// Low-register, full-wave (`d_slices` threads, `spt = 1`) split-KV GQA decode
// SDPA for `d_slices` in {32, 64, 128} (`head_dim` in {128, 256, 512}).
// Keeping one slice per thread avoids register spilling across barriers on
// Adreno and Mali while grouping `heads` query heads per KV head, striding KV
// blocks across splits (`b_idx += splits`), and using a 2-barrier race-free
// reduction (`red` + double-buffered `red_out`).
std::string GenerateDecodeSdpaWgWideCode(const ::ml_drift::GpuInfo& gpu_info,
                                         int d_slices, int heads, int splits,
                                         bool use_q_local, bool has_cache,
                                         bool has_gate) {
  static constexpr char kLane[] = "xyzw";
  const int stride_k = d_slices / 8;
  const auto q_ref = [&](int g) {
    return use_q_local ? absl::StrCat("q_local[", g * d_slices, " + tid]")
                       : absl::StrCat("q", g);
  };
  std::string c;
  if (gpu_info.IsApiOpenCl()) {
    absl::StrAppend(&c, "__attribute__((reqd_work_group_size(", d_slices,
                    ", 1, 1)))\n");
  }
  absl::StrAppend(
      &c, "MAIN_FUNCTION($0) {\n", "  int tid = ucl::GetLocalId<0>();\n",
      "  int group_x = ucl::GetGroupId<0>();\n",
      "  int part = group_x / args.q.Batch();\n",
      "  int B = group_x % args.q.Batch();\n",
      "  int h_q0 = ucl::GetGroupId<1>() * ", heads, ";\n",
      "  int h_kv = h_q0 / args.gqa_ratio;\n", "  args.q.SetBatchRef(B);\n",
      "  args.k.SetBatchRef(B);\n", "  args.v.SetBatchRef(B);\n",
      "  args.mask.SetBatchRef(min(B, args.mask.Batch() - 1));\n");
  if (has_cache) {
    absl::StrAppend(&c, "  args.k_cache.SetBatchRef(B);\n",
                    "  args.v_cache.SetBatchRef(B);\n");
  }
  if (splits > 1) {
    absl::StrAppend(&c, "  args.partial_out.SetBatchRef(B);\n",
                    "  args.partial_ml.SetBatchRef(B);\n",
                    "  int b_start = part;\n");
  } else {
    absl::StrAppend(&c, "  int b_start = 0;\n");
  }
  absl::StrAppend(&c, "  int b_end = args.num_blocks;\n");
  if (use_q_local) {
    absl::StrAppend(&c, "  __local float4 q_local[", heads * d_slices, "];\n");
    for (int g = 0; g < heads; ++g) {
      absl::StrAppend(&c, "  q_local[", g * d_slices,
                      " + tid] = ucl::Convert<float4>(args.q.Read(0, h_q0 + ",
                      g, ", tid)) * args.scale;\n");
    }
  } else {
    for (int g = 0; g < heads; ++g) {
      absl::StrAppend(&c, "  float4 q", g,
                      " = ucl::Convert<float4>(args.q.Read(0, h_q0 + ", g,
                      ", tid)) * args.scale;\n");
    }
  }
  for (int g = 0; g < heads; ++g) {
    absl::StrAppend(&c, "  float4 acc", g, " = ucl::Init<float4>(0.0f);\n",
                    "  float m", g, " = -1e30f;\n", "  float l", g,
                    " = 0.0f;\n");
  }
  // Single-buffered `red` (all reads finish before Barrier 2) paired with a
  // double-buffered `red_out` (prevents a fast wave from overwriting iter `k`'s
  // broadcast slots before a slow wave finishes reading them).
  absl::StrAppend(&c, "  __local float4 red[", heads * d_slices, "];\n",
                  "  __local float4 red_out[", 2 * heads * 8, "];\n",
                  "  int buf = 0;\n");
  absl::StrAppend(
      &c, "  for (int b_idx = b_start; b_idx < b_end; b_idx += ", splits,
      R"() {
    int j_base = b_idx * 4;
    float4 m_vec = ucl::Convert<float4>(args.mask.Read(0, 0, b_idx));
    if (j_base + 0 >= args.kv_len) m_vec.x = -1e30f;
    if (j_base + 1 >= args.kv_len) m_vec.y = -1e30f;
    if (j_base + 2 >= args.kv_len) m_vec.z = -1e30f;
    if (j_base + 3 >= args.kv_len) m_vec.w = -1e30f;
    if (max(max(m_vec.x, m_vec.y), max(m_vec.z, m_vec.w)) < -1e4f) {
      continue;
    }
)");
  for (int g = 0; g < heads; ++g) {
    absl::StrAppend(&c, "    float4 d", g, " = ucl::Init<float4>(0.0f);\n");
  }
  if (has_cache) {
    absl::StrAppend(
        &c,
        "    bool full_cache_block = (j_base + 3 < args.cache_len) && "
        "(min(min(m_vec.x, m_vec.y), min(m_vec.z, m_vec.w)) >= -1e4f);\n"
        "    if (full_cache_block) {\n");
    if (heads <= 4) {
      absl::StrAppend(
          &c,
          "      float4 k0 = ucl::Convert<float4>(args.k_cache.Read(j_base + "
          "0, h_kv, tid));\n"
          "      float4 k1 = ucl::Convert<float4>(args.k_cache.Read(j_base + "
          "1, h_kv, tid));\n"
          "      float4 k2 = ucl::Convert<float4>(args.k_cache.Read(j_base + "
          "2, h_kv, tid));\n"
          "      float4 k3 = ucl::Convert<float4>(args.k_cache.Read(j_base + "
          "3, h_kv, tid));\n");
      for (int g = 0; g < heads; ++g) {
        const std::string qr = q_ref(g);
        absl::StrAppend(&c, "      d", g, " = ucl::Init<float4>(dot(", qr,
                        ", k0), dot(", qr, ", k1), dot(", qr, ", k2), dot(", qr,
                        ", k3));\n");
      }
    } else {
      for (int i = 0; i < 4; ++i) {
        const std::string lane(1, kLane[i]);
        absl::StrAppend(
            &c,
            "      { float4 kv = ucl::Convert<float4>(args.k_cache.Read("
            "j_base + ",
            i, ", h_kv, tid));\n");
        for (int g = 0; g < heads; ++g) {
          absl::StrAppend(&c, "        d", g, ".", lane, " = dot(", q_ref(g),
                          ", kv);\n");
        }
        absl::StrAppend(&c, "      }\n");
      }
    }
    absl::StrAppend(&c, "    } else {\n");
  }
  for (int i = 0; i < 4; ++i) {
    const std::string lane(1, kLane[i]);
    absl::StrAppend(&c, "    if (m_vec.", lane, " >= -1e4f) {\n",
                    "      int k_idx = j_base + ", i, ";\n");
    if (has_cache) {
      absl::StrAppend(
          &c,
          "      float4 kv = (k_idx < args.cache_len)\n"
          "          ? ucl::Convert<float4>(args.k_cache.Read(k_idx, h_kv, "
          "tid))\n"
          "          : ucl::Convert<float4>(args.k.Read(k_idx - "
          "args.cache_len, h_kv, tid));\n");
    } else {
      absl::StrAppend(
          &c,
          "      float4 kv = ucl::Convert<float4>(args.k.Read(k_idx, h_kv, "
          "tid));\n");
    }
    for (int g = 0; g < heads; ++g) {
      absl::StrAppend(&c, "      d", g, ".", lane, " = dot(", q_ref(g),
                      ", kv);\n");
    }
    absl::StrAppend(&c, "    }\n");
  }
  if (has_cache) {
    absl::StrAppend(&c, "    }\n");
  }
  for (int g = 0; g < heads; ++g) {
    absl::StrAppend(&c, "    red[", g * d_slices, " + tid] = d", g, ";\n");
  }
  absl::StrAppend(&c, "    ucl::SyncThreads<WorkGroup, Local>();\n",
                  "    for (int r = tid; r < ", heads * 8, "; r += ", d_slices,
                  ") {\n", "      int base = (r / 8) * ", d_slices,
                  " + (r % 8);\n", "      float4 sum = red[base]");
  for (int k = 1; k < stride_k; ++k) {
    absl::StrAppend(&c, " + red[base + ", k * 8, "]");
  }
  absl::StrAppend(&c, ";\n      red_out[buf + r] = sum;\n    }\n",
                  "    ucl::SyncThreads<WorkGroup, Local>();\n");
  for (int g = 0; g < heads; ++g) {
    absl::StrAppend(&c, "    d", g, " =");
    for (int i = 0; i < 8; ++i) {
      absl::StrAppend(&c, i == 0 ? " " : " + ", "red_out[buf + ", g * 8 + i,
                      "]");
    }
    absl::StrAppend(&c, ";\n");
  }
  absl::StrAppend(&c, "    buf = ", heads * 8, " - buf;\n");

  for (int g = 0; g < heads; ++g) {
    absl::StrAppend(
        &c, "    float4 p_", g, ";\n", "    {\n", "      float4 s = d", g,
        " + m_vec;\n", "      float m_new = max(m", g,
        ", max(max(s.x, s.y), max(s.z, s.w)));\n",
        "      float alpha = exp2((m", g, " - m_new) * 1.44269504f);\n");
    for (int i = 0; i < 4; ++i) {
      const std::string lane(1, kLane[i]);
      absl::StrAppend(&c, "      float p", i, " = (m_vec.", lane,
                      " >= -1e4f) ? exp2((s.", lane,
                      " - m_new) * 1.44269504f) : 0.0f;\n");
    }
    absl::StrAppend(&c, "      p_", g,
                    " = ucl::Init<float4>(p0, p1, p2, p3);\n", "      l", g,
                    " = l", g, " * alpha + p0 + p1 + p2 + p3;\n", "      m", g,
                    " = m_new;\n", "      acc", g, " *= alpha;\n", "    }\n");
  }
  if (has_cache) {
    absl::StrAppend(&c, "    if (full_cache_block) {\n");
    if (heads <= 4) {
      absl::StrAppend(
          &c,
          "      float4 v0 = ucl::Convert<float4>(args.v_cache.Read(j_base + "
          "0, h_kv, tid));\n"
          "      float4 v1 = ucl::Convert<float4>(args.v_cache.Read(j_base + "
          "1, h_kv, tid));\n"
          "      float4 v2 = ucl::Convert<float4>(args.v_cache.Read(j_base + "
          "2, h_kv, tid));\n"
          "      float4 v3 = ucl::Convert<float4>(args.v_cache.Read(j_base + "
          "3, h_kv, tid));\n");
      for (int g = 0; g < heads; ++g) {
        absl::StrAppend(&c, "      acc", g, " += p_", g, ".x * v0 + p_", g,
                        ".y * v1 + p_", g, ".z * v2 + p_", g, ".w * v3;\n");
      }
    } else {
      for (int i = 0; i < 4; ++i) {
        const std::string lane(1, kLane[i]);
        absl::StrAppend(
            &c,
            "      { float4 vv = ucl::Convert<float4>(args.v_cache.Read("
            "j_base + ",
            i, ", h_kv, tid));\n");
        for (int g = 0; g < heads; ++g) {
          absl::StrAppend(&c, "        acc", g, " += p_", g, ".", lane,
                          " * vv;\n");
        }
        absl::StrAppend(&c, "      }\n");
      }
    }
    absl::StrAppend(&c, "    } else {\n");
  }
  for (int i = 0; i < 4; ++i) {
    const std::string lane(1, kLane[i]);
    absl::StrAppend(&c, "    if (m_vec.", lane, " >= -1e4f) {\n",
                    "      int k_idx = j_base + ", i, ";\n");
    if (has_cache) {
      absl::StrAppend(
          &c,
          "      float4 vv = (k_idx < args.cache_len)\n"
          "          ? ucl::Convert<float4>(args.v_cache.Read(k_idx, h_kv, "
          "tid))\n"
          "          : ucl::Convert<float4>(args.v.Read(k_idx - "
          "args.cache_len, h_kv, tid));\n");
    } else {
      absl::StrAppend(
          &c,
          "      float4 vv = ucl::Convert<float4>(args.v.Read(k_idx, h_kv, "
          "tid));\n");
    }
    for (int g = 0; g < heads; ++g) {
      absl::StrAppend(&c, "      acc", g, " += p_", g, ".", lane, " * vv;\n");
    }
    absl::StrAppend(&c, "    }\n");
  }
  if (has_cache) {
    absl::StrAppend(&c, "    }\n");
  }
  absl::StrAppend(&c, "  }\n");
  for (int g = 0; g < heads; ++g) {
    if (splits > 1) {
      absl::StrAppend(
          &c,
          "  { args.partial_out::type lrt_wv = "
          "ucl::Convert<args.partial_out::type>(acc",
          g, "); args.partial_out.Write(lrt_wv, part, h_q0 + ", g,
          ", tid); }\n", "  if (tid == 0) {\n",
          "    float4 ml = ucl::Init<float4>(m", g, ", l", g,
          ", 0.0f, 0.0f);\n",
          "    args.partial_ml.Write(ucl::Convert<args.partial_ml::type>(ml), "
          "part, h_q0 + ",
          g, ", 0);\n", "  }\n");
      continue;
    }
    absl::StrAppend(&c, "  {\n", "    float inv_l = (l", g,
                    " > 0.0f) ? (1.0f / l", g, ") : 0.0f;\n",
                    "    int out_base = (h_q0 + ", g, ") * ", d_slices, ";\n",
                    "    float4 o = acc", g, " * inv_l;\n");
    if (has_gate) {
      absl::StrAppend(&c,
                      "    o = o / (ucl::Init<float4>(1.0f) + "
                      "exp(-ucl::Convert<float4>(args.gate.Read(0, B, out_base "
                      "+ tid))));\n");
    }
    absl::StrAppend(&c,
                    "    { args.out::type lrt_wv = "
                    "ucl::Convert<args.out::type>(o); args.out.Write(lrt_wv, "
                    "0, B, out_base + tid); }\n  }\n");
  }
  absl::StrAppend(&c, "}\n");
  return c;
}

absl::Status AddDecodeSdpaWgWide(
    MlDriftBuildContext& ctx, const GqaSdpaGateOperation& data,
    const MlDriftTensorHandle& q, const MlDriftTensorHandle& k,
    const MlDriftTensorHandle& v, const MlDriftTensorHandle& k_cache,
    const MlDriftTensorHandle& v_cache, const MlDriftTensorHandle& mask,
    const MlDriftTensorHandle& gate, const MlDriftTensorHandle& out, int batch,
    int cache_len, int kv_len, int d_slices) {
  const ::ml_drift::GpuInfo& gpu_info = ctx.gpu_model_builder->gpu_info();
  const int num_heads = data.num_heads;
  const int gqa_ratio = num_heads / data.num_kv_heads;
  const bool prefer_four_heads =
      gpu_info.IsAdreno() &&
      (gpu_info.adreno_info.adreno_gpu == ::ml_drift::AdrenoGpu::kAdreno840 ||
       gpu_info.adreno_info.adreno_gpu == ::ml_drift::AdrenoGpu::kAdreno850);
  int max_heads = prefer_four_heads ? 4 : 2;
  if (const char* heads_env = std::getenv("LRT_SDPA_DECODE_HEADS")) {
    int val = 0;
    if (absl::SimpleAtoi(heads_env, &val) && val >= 1 && val <= 8) {
      max_heads = val;
    }
  }
  const auto local_bytes = [d_slices](int h) {
    const int q_bytes = (h >= 4) ? (h * d_slices * 16) : 0;
    return q_bytes + h * d_slices * 16 + 2 * h * 8 * 16;
  };
  int heads = 1;
  for (int h = std::min(gqa_ratio, max_heads); h >= 1; --h) {
    if (gqa_ratio % h == 0 && local_bytes(h) <= kFlashLocalMemoryBudget) {
      heads = h;
      break;
    }
  }
  const bool use_q_local = heads >= 4;
  const int head_groups = num_heads / heads;
  const int splits = DecodeSdpaWgWideSplits(kv_len, head_groups, heads);
  const int num_blocks = (kv_len + 3) / 4;
  const int head_dim = data.head_dim;

  LRT_TENSOR_RETURN_IF_ERROR(CheckGridProductFitsInt(
      "GqaSdpaGate", "decode_wg_wide x", d_slices, splits, batch));
  std::vector<MlDriftTensorHandle> srcs = {q, k, v};
  auto op = std::make_unique<FixedWorkgroupOp>(
      ::ml_drift::int3(d_slices * splits * batch, head_groups, 1),
      ::ml_drift::int3(d_slices, 1, 1));
  op->AddSrcTensor("q", q.tensor_desc);
  op->AddSrcTensor("k", k.tensor_desc);
  op->AddSrcTensor("v", v.tensor_desc);
  if (data.has_cache) {
    op->AddSrcTensor("k_cache", k_cache.tensor_desc);
    op->AddSrcTensor("v_cache", v_cache.tensor_desc);
    srcs.push_back(k_cache);
    srcs.push_back(v_cache);
  }
  op->AddSrcTensor("mask", mask.tensor_desc);
  srcs.push_back(mask);
  op->args_.AddInt("cache_len", cache_len);
  op->args_.AddInt("kv_len", kv_len);
  op->args_.AddInt("num_blocks", num_blocks);
  op->args_.AddInt("gqa_ratio", gqa_ratio);
  op->args_.AddFloat("scale", data.scale);
  RecordDecodeParameters(ctx, splits, heads, d_slices);
  op->code_ = GenerateDecodeSdpaWgWideCode(gpu_info, d_slices, heads, splits,
                                           use_q_local, data.has_cache,
                                           data.has_gate && splits == 1);
  if (splits == 1) {
    if (data.has_gate) {
      op->AddSrcTensor("gate", gate.tensor_desc);
      srcs.push_back(gate);
    }
    op->AddDstTensor("out", out.tensor_desc);
    ctx.gpu_model_builder->AddGpuOperation(srcs, {out}, std::move(op),
                                           "gqa_sdpa_decode_wg_wide");
    return absl::OkStatus();
  }

  auto partial_out = ctx.gpu_model_builder->AddTensor(
      ml_drift::BHWC(batch, num_heads, splits, head_dim),
      ml_drift::DataType::kFloat32);
  auto partial_ml = ctx.gpu_model_builder->AddTensor(
      ml_drift::BHWC(batch, num_heads, splits, 4),
      ml_drift::DataType::kFloat32);
  op->AddDstTensor("partial_out", partial_out.tensor_desc);
  op->AddDstTensor("partial_ml", partial_ml.tensor_desc);
  ctx.gpu_model_builder->AddGpuOperation(srcs, {partial_out, partial_ml},
                                         std::move(op),
                                         "gqa_sdpa_split_kv_wg_wide");

  auto reduce_op = std::make_unique<FixedWorkgroupOp>(
      ::ml_drift::int3(d_slices * batch, num_heads, 1),
      ::ml_drift::int3(d_slices, 1, 1));
  std::vector<MlDriftTensorHandle> reduce_srcs = {partial_out, partial_ml};
  reduce_op->AddSrcTensor("partial_out", partial_out.tensor_desc);
  reduce_op->AddSrcTensor("partial_ml", partial_ml.tensor_desc);
  if (data.has_gate) {
    reduce_op->AddSrcTensor("gate", gate.tensor_desc);
    reduce_srcs.push_back(gate);
  }
  reduce_op->AddDstTensor("out", out.tensor_desc);
  std::string reduce_code;
  if (gpu_info.IsApiOpenCl()) {
    absl::StrAppend(&reduce_code, "__attribute__((reqd_work_group_size(",
                    d_slices, ", 1, 1)))\n");
  }
  absl::StrAppend(&reduce_code,
                  "MAIN_FUNCTION($0) {\n"
                  "  int B = ucl::GetGroupId<0>();\n"
                  "  int h_q = ucl::GetGroupId<1>();\n"
                  "  int tid = ucl::GetLocalId<0>();\n"
                  "  args.partial_out.SetBatchRef(B);\n"
                  "  args.partial_ml.SetBatchRef(B);\n"
                  "  float4 acc = ucl::Init<float4>(0.0f);\n"
                  "  float m_i = -1e30f;\n"
                  "  float l_i = 0.0f;\n"
                  "  for (int part = 0; part < ",
                  splits,
                  "; ++part) {\n"
                  "    float4 ml = "
                  "ucl::Convert<float4>(args.partial_ml.Read(part, h_q, 0));\n"
                  "    if (ml.y <= 0.0f) {\n"
                  "      continue;\n"
                  "    }\n"
                  "    float m_new = max(m_i, ml.x);\n"
                  "    float alpha = exp2((m_i - m_new) * 1.44269504f);\n"
                  "    float beta = exp2((ml.x - m_new) * 1.44269504f);\n"
                  "    float4 p = "
                  "ucl::Convert<float4>(args.partial_out.Read(part, h_q, "
                  "tid));\n"
                  "    acc = acc * alpha + p * beta;\n"
                  "    l_i = l_i * alpha + ml.y * beta;\n"
                  "    m_i = m_new;\n"
                  "  }\n"
                  "  float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;\n"
                  "  int out_base = h_q * ",
                  d_slices,
                  ";\n"
                  "  float4 out0 = acc * inv_l;\n");
  if (data.has_gate) {
    absl::StrAppend(&reduce_code,
                    "  out0 = out0 / (ucl::Init<float4>(1.0f) + "
                    "exp(-ucl::Convert<float4>(args.gate.Read(0, B, out_base "
                    "+ tid))));\n");
  }
  absl::StrAppend(&reduce_code,
                  "  { args.out::type lrt_wv = "
                  "ucl::Convert<args.out::type>(out0); args.out.Write(lrt_wv, "
                  "0, B, out_base + tid); }\n}\n");
  reduce_op->code_ = std::move(reduce_code);
  ctx.gpu_model_builder->AddGpuOperation(
      reduce_srcs, {out}, std::move(reduce_op), "gqa_sdpa_reduce_kv_wg_wide");
  return absl::OkStatus();
}

}  // namespace

// ============================================================================
// 1. SwiGluMlpGateUpOperation
// ============================================================================

absl::Status OpMixin<SwiGluMlpGateUpOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(const SwiGluMlpGateUpOperation& data,
                              op.As<SwiGluMlpGateUpOperation>());
  const auto& gpu_info = ctx.gpu_model_builder->gpu_info();
  const bool use_fast_exp_tanh =
      gpu_info.IsApiOpenCl() && (gpu_info.IsAdreno() || gpu_info.IsMali());
  const std::string tanh_expr =
      use_fast_exp_tanh ? R"(float4 exp2x = native_exp(2.0f * inner);
  float4 tanh_val = (exp2x - ucl::Init<float4>(1.0f)) / (exp2x + ucl::Init<float4>(1.0f));)"
                        : R"(float4 tanh_val = tanh(inner);)";
  const std::string act_mul_expr =
      data.use_gelu
          ? absl::StrReplaceAll(
                R"(float4 g3_val = g_val * g_val * g_val;
  float4 inner = clamp(0.7978845608f * (g_val + 0.044715f * g3_val),
                       ucl::Init<float4>(-10.0f), ucl::Init<float4>(10.0f));
  TANH_EXPR
  float4 res = 0.5f * g_val * (ucl::Init<float4>(1.0f) + tanh_val) * u_val;)",
                {{"TANH_EXPR", tanh_expr}})
          : R"(float4 res = (g_val * u_val) / (ucl::Init<float4>(1.0f) + exp(-g_val));)";
  if (op.inputs.size() == 1) {
    LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
    LRT_TENSOR_ASSIGN_OR_RETURN(auto gate_up,
                                GetTensorHandle(ctx, op.inputs[0]));
    LRT_TENSOR_ASSIGN_OR_RETURN(auto out, GetTensorHandle(ctx, outputs[0]));
    const int out_slices =
        ml_drift::DivideRoundUp(out.tensor_desc.GetBHWCShape().c, 4);
    const std::string clamp_fp16 =
        out.tensor_desc.GetDataType() == ml_drift::DataType::kFloat16
            ? "res = clamp(res, ucl::Init<float4>(-65504.0f), "
              "ucl::Init<float4>(65504.0f));"
            : "";

    ml_drift::GPUOperation gpu_op;
    gpu_op.AddSrcTensor("gate_up", gate_up.tensor_desc);
    gpu_op.AddDstTensor("out", out.tensor_desc);
    gpu_op.args_.AddInt("out_slices", out_slices);
    gpu_op.tensor_to_grid_ = ml_drift::TensorToGrid::kWBToX_HDToY_SToZ;
    gpu_op.code_ = absl::StrReplaceAll(
        R"(
MAIN_FUNCTION($0) {
  int linear_xb = ucl::GetGlobalId<0>();
  int X = linear_xb / args.out.Batch();
  int B = linear_xb % args.out.Batch();
  int Y = ucl::GetGlobalId<1>();
  int S = ucl::GetGlobalId<2>();
  if (X >= args.out.Width() || Y >= args.out.Height() || S >= args.out.Slices()) {
    return;
  }
  args.gate_up.SetBatchRef(B);
  args.out.SetBatchRef(B);
  float4 g_val = ucl::Convert<float4>(args.gate_up.Read(X, Y, S));
  float4 u_val = ucl::Convert<float4>(args.gate_up.Read(X, Y, S + args.out_slices));
  ACT_MUL_EXPR
  CLAMP_FP16
  { args.out::type lrt_wv = ucl::Convert<args.out::type>(res); args.out.Write(lrt_wv, X, Y, S); }
}
)",
        {{"ACT_MUL_EXPR", act_mul_expr}, {"CLAMP_FP16", clamp_fp16}});
    ctx.gpu_model_builder->AddGpuOperation(
        {gate_up}, {out},
        std::make_unique<ml_drift::GPUOperation>(std::move(gpu_op)),
        "swiglu_mlp_gate_up");
    return CheckGpuOpOk(ctx, op);
  }
  if (op.inputs.size() != 2) {
    return absl::InvalidArgumentError(
        absl::StrCat("SwiGluMlpGateUp on ML Drift expects 1 or 2 inputs, got ",
                     op.inputs.size()));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto gate, GetTensorHandle(ctx, op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto up, GetTensorHandle(ctx, op.inputs[1]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto out, GetTensorHandle(ctx, outputs[0]));

  if (gate.tensor_desc.GetDataType() != up.tensor_desc.GetDataType()) {
    up = ctx.gpu_model_builder->Cast(up, gate.tensor_desc.GetDataType());
  }

  // ML Drift links a two-input elementwise op into the producer of its first
  // input once the second input is ready, so the later of the two projections
  // (the larger tensor id) goes first: the SwiGLU then runs in the epilogue of
  // that FullyConnected (as `CreateBinaryElementwiseOp` orders Add / Mul). A
  // linked op has no `dst_tensor` object, so the output type is spelled out.
  const bool up_first = up.id > gate.id;
  const MlDriftTensorHandle& first = up_first ? up : gate;
  const MlDriftTensorHandle& second = up_first ? gate : up;
  const std::string clamp_fp16 =
      out.tensor_desc.GetDataType() == ml_drift::DataType::kFloat16
          ? "res = clamp(res, ucl::Init<float4>(-65504.0f), "
            "ucl::Init<float4>(65504.0f));"
          : "";
  ml_drift::ElementwiseDescriptor op_desc;
  op_desc.code = absl::StrReplaceAll(
      R"(
    float4 g_val = ucl::Convert<float4>(GATE_VALUE);
    float4 u_val = ucl::Convert<float4>(UP_VALUE);
    ACT_MUL_EXPR
    CLAMP_FP16
    out_value = ucl::Convert<OUT_TYPE>(res);
  )",
      {{"GATE_VALUE", up_first ? "in2_value" : "in_value"},
       {"UP_VALUE", up_first ? "in_value" : "in2_value"},
       {"ACT_MUL_EXPR", act_mul_expr},
       {"CLAMP_FP16", clamp_fp16},
       {"OUT_TYPE",
        ml_drift::ToUclDataType(out.tensor_desc.GetDataType(), 4)}});

  ml_drift::OperationDef definition;
  definition.src_tensors.push_back(first.tensor_desc);
  definition.src_tensors.push_back(second.tensor_desc);
  definition.dst_tensors.push_back(out.tensor_desc);

  ctx.gpu_model_builder->AddGpuOperation(
      {first, second}, {out},
      std::make_unique<ml_drift::GPUOperation>(ml_drift::CreateGpuOperation(
          definition, std::move(op_desc), second.tensor_desc.GetBHWCShape(),
          out.tensor_desc.GetBHWCShape())),
      "swiglu_mlp_gate_up");
  return CheckGpuOpOk(ctx, op);
}

// ============================================================================
// 2. GqaQkvPrepOperation
// ============================================================================

namespace {

absl::Status AppendKvCacheWritesToQkvPrep(FixedWorkgroupOp& op,
                                          const MlDriftTensorHandle& kv_pos,
                                          const MlDriftTensorHandle& k_cache,
                                          const MlDriftTensorHandle& v_cache,
                                          int kv_cache_capacity,
                                          bool kv_cache_ring_buffer) {
  op.AddSrcTensor("kv_pos", kv_pos.tensor_desc);
  op.AddDstTensor("k_cache", k_cache.tensor_desc);
  op.AddDstTensor("v_cache", v_cache.tensor_desc);
  op.args_.AddInt("kv_cap", kv_cache_capacity);
  op.args_.AddInt("kv_ring", kv_cache_ring_buffer ? 1 : 0);

  constexpr absl::string_view kMain = "MAIN_FUNCTION($0) {\n";
  const size_t main_pos = op.code_.find(kMain);
  if (main_pos == std::string::npos) {
    return absl::InternalError("GqaQkvPrep: no MAIN_FUNCTION");
  }
  op.code_.insert(main_pos + kMain.size(),
                  R"(  int lrt_kv_pos = args.kv_pos.Read(0, 0, 0).x;
  int lrt_kv_slot = -1;
  if (lrt_kv_pos >= 0 && args.kv_cap > 0) {
    lrt_kv_slot = args.kv_ring != 0 ? lrt_kv_pos % args.kv_cap : lrt_kv_pos;
    if (lrt_kv_slot >= args.kv_cap) lrt_kv_slot = -1;
  }
)");
  constexpr absl::string_view kKvBatch =
      "args.k_out.SetBatchRef(B);\n  args.v_out.SetBatchRef(B);";
  if (const size_t batch_pos = op.code_.find(kKvBatch);
      batch_pos != std::string::npos) {
    op.code_.insert(
        batch_pos + kKvBatch.size(),
        "\n  args.k_cache.SetBatchRef(B);\n  args.v_cache.SetBatchRef(B);");
  }
  struct CacheWriteTarget {
    absl::string_view out;
    absl::string_view cache;
    absl::string_view head;
  };
  for (const CacheWriteTarget& target :
       {CacheWriteTarget{.out = "k_out", .cache = "k_cache", .head = "hk"},
        CacheWriteTarget{.out = "v_out", .cache = "v_cache", .head = "hv"}}) {
    const std::string prefix = absl::StrCat(
        "args.", target.out, ".Write(lrt_wv, t, ", target.head, ", ");
    size_t pos = 0;
    int target_writes = 0;
    while ((pos = op.code_.find(prefix, pos)) != std::string::npos) {
      const size_t end = op.code_.find(");", pos);
      if (end == std::string::npos) {
        return absl::InternalError("GqaQkvPrep: unterminated write");
      }
      const std::string slice(
          op.code_.substr(pos + prefix.size(), end - pos - prefix.size()));
      const std::string cache_write = absl::StrCat(
          " if (lrt_kv_slot >= 0) args.", target.cache,
          ".Write(lrt_wv, lrt_kv_slot, ", target.head, ", ", slice, ");");
      op.code_.insert(end + 2, cache_write);
      pos = end + 2 + cache_write.size();
      ++target_writes;
    }
    if (target_writes == 0) {
      return absl::InternalError(
          absl::StrCat("GqaQkvPrep: no ", target.out, " writes"));
    }
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status OpMixin<GqaQkvPrepOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(const GqaQkvPrepOperation& data,
                              op.As<GqaQkvPrepOperation>());
  const bool write_kv_cache = !data.q_only && data.write_kv_cache;
  const int expected_inputs = data.q_only ? 4 : (write_kv_cache ? 8 : 7);
  if (op.inputs.size() != expected_inputs) {
    return absl::InvalidArgumentError(
        absl::StrCat("GqaQkvPrep expects ", expected_inputs, " inputs, got ",
                     op.inputs.size()));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  const int expected_outputs =
      data.q_only ? (data.gated_q_proj ? 2 : 1)
                  : ((data.gated_q_proj ? 4 : 3) + (write_kv_cache ? 2 : 0));
  if (outputs.size() != expected_outputs) {
    return absl::InvalidArgumentError(
        absl::StrCat("GqaQkvPrep expects ", expected_outputs, " outputs, got ",
                     outputs.size()));
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(auto q_raw, GetTensorHandle(ctx, op.inputs[0]));
  MlDriftTensorHandle k_raw;
  MlDriftTensorHandle v_raw;
  MlDriftTensorHandle q_norm;
  MlDriftTensorHandle k_norm;
  MlDriftTensorHandle cos;
  MlDriftTensorHandle sin;
  MlDriftTensorHandle kv_pos;
  if (data.q_only) {
    LRT_TENSOR_ASSIGN_OR_RETURN(q_norm, GetTensorHandle(ctx, op.inputs[1]));
    LRT_TENSOR_ASSIGN_OR_RETURN(cos, GetTensorHandle(ctx, op.inputs[2]));
    LRT_TENSOR_ASSIGN_OR_RETURN(sin, GetTensorHandle(ctx, op.inputs[3]));
  } else {
    LRT_TENSOR_ASSIGN_OR_RETURN(k_raw, GetTensorHandle(ctx, op.inputs[1]));
    LRT_TENSOR_ASSIGN_OR_RETURN(v_raw, GetTensorHandle(ctx, op.inputs[2]));
    LRT_TENSOR_ASSIGN_OR_RETURN(q_norm, GetTensorHandle(ctx, op.inputs[3]));
    LRT_TENSOR_ASSIGN_OR_RETURN(k_norm, GetTensorHandle(ctx, op.inputs[4]));
    LRT_TENSOR_ASSIGN_OR_RETURN(cos, GetTensorHandle(ctx, op.inputs[5]));
    LRT_TENSOR_ASSIGN_OR_RETURN(sin, GetTensorHandle(ctx, op.inputs[6]));
    if (write_kv_cache) {
      LRT_TENSOR_ASSIGN_OR_RETURN(kv_pos, GetTensorHandle(ctx, op.inputs[7]));
    }
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(auto q_out, GetTensorHandle(ctx, outputs[0]));
  MlDriftTensorHandle gate_out;
  if (data.gated_q_proj) {
    LRT_TENSOR_ASSIGN_OR_RETURN(gate_out, GetTensorHandle(ctx, outputs[1]));
  }
  MlDriftTensorHandle k_out;
  MlDriftTensorHandle v_out;
  MlDriftTensorHandle k_cache_out;
  MlDriftTensorHandle v_cache_out;
  if (!data.q_only) {
    const int k_idx = data.gated_q_proj ? 2 : 1;
    LRT_TENSOR_ASSIGN_OR_RETURN(k_out, GetTensorHandle(ctx, outputs[k_idx]));
    LRT_TENSOR_ASSIGN_OR_RETURN(v_out,
                                GetTensorHandle(ctx, outputs[k_idx + 1]));
    if (write_kv_cache) {
      LRT_TENSOR_ASSIGN_OR_RETURN(k_cache_out,
                                  GetTensorHandle(ctx, outputs[k_idx + 2]));
      LRT_TENSOR_ASSIGN_OR_RETURN(v_cache_out,
                                  GetTensorHandle(ctx, outputs[k_idx + 3]));
    }
  }

  const auto q_shape = q_out.tensor_desc.GetBHWCShape();
  const int batch = q_shape.b;
  const int num_heads = data.num_heads;
  const int num_kv_heads = data.num_kv_heads;
  const int seq_len = q_shape.w;
  const int head_dim = data.head_dim;
  const int rotary_dim = data.rotary_dim;
  if (num_kv_heads <= 0 || num_heads <= 0 || num_heads % num_kv_heads != 0 ||
      head_dim <= 0 || head_dim % 4 != 0 || batch <= 0 || seq_len <= 0 ||
      rotary_dim < 0 || rotary_dim > head_dim ||
      (rotary_dim != 0 && rotary_dim != 4 && rotary_dim % 8 != 0) ||
      (write_kv_cache && (seq_len != 1 || data.kv_cache_capacity <= 0)) ||
      int64_t{num_heads} + 2 * int64_t{num_kv_heads} >
          std::numeric_limits<int>::max()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid GqaQkvPrep dimensions: num_heads=", num_heads,
                     ", num_kv_heads=", num_kv_heads, ", head_dim=", head_dim,
                     ", rotary_dim=", rotary_dim, ", batch=", batch,
                     ", seq_len=", seq_len, ", write_kv_cache=", write_kv_cache,
                     ", kv_cache_capacity=", data.kv_cache_capacity));
  }
  const int d_slices = head_dim / 4;
  const int rot_slices = rotary_dim / 4;
  const int half_rot_slices = rotary_dim / 8;
  const int half_rot = rotary_dim / 2;
  // `rope_proportion > 0.0f` (rather than `<= 0.0f`) maps NaN to 0 rotated
  // pairs, matching `RopeTables` and `ApplyPartialOrFullRoPE`.
  const int rope_angles =
      data.rope_proportion >= 1.0f
          ? half_rot
          : (data.rope_proportion > 0.0f
                 ? std::clamp(static_cast<int>(data.rope_proportion *
                                               static_cast<float>(half_rot)),
                              0, half_rot)
                 : 0);
  const int active_rot_slices = (rope_angles + 3) / 4;
  const int full_rot_slices = rope_angles / 4;
  const int tail_rot_lanes = rope_angles % 4;
  const int total_heads =
      data.q_only ? num_heads : (num_heads + 2 * num_kv_heads);
  const bool k_in_q = !data.q_only && (k_raw.id == q_raw.id);
  const bool v_uses_k = !data.q_only && data.use_k_as_v;
  const bool v_in_q =
      !data.q_only && (v_uses_k ? k_in_q : (v_raw.id == q_raw.id));
  const bool v_in_k =
      !data.q_only && !v_in_q && (v_uses_k || v_raw.id == k_raw.id);
  const int q_raw_slices =
      ml_drift::DivideRoundUp(q_raw.tensor_desc.GetBHWCShape().c, 4);
  {
    // The ranges that the kernels below read and write.
    constexpr absl::string_view kOp = "GqaQkvPrep";
    const int64_t q_slices = int64_t{num_heads} * d_slices;
    const int64_t kv_slices = int64_t{num_kv_heads} * d_slices;
    const int64_t q_total = (data.gated_q_proj ? 2 : 1) * q_slices;
    int64_t q_raw_end = q_total;
    if (k_in_q) q_raw_end = std::max(q_raw_end, q_total + kv_slices);
    if (v_in_q) {
      const int64_t v_offset =
          (!v_uses_k && q_raw_slices >= q_total + 2 * kv_slices)
              ? (q_total + kv_slices)
              : q_total;
      q_raw_end = std::max(q_raw_end, v_offset + kv_slices);
    }
    LRT_TENSOR_RETURN_IF_ERROR(
        CheckMinBhwcShape(kOp, "q_raw", q_raw, 1, batch, seq_len, q_raw_end));
    if (!data.q_only && !k_in_q) {
      LRT_TENSOR_RETURN_IF_ERROR(
          CheckMinBhwcShape(kOp, "k_raw", k_raw, 1, batch, seq_len, kv_slices));
    }
    if (!data.q_only && !v_in_q && !v_in_k) {
      LRT_TENSOR_RETURN_IF_ERROR(
          CheckMinBhwcShape(kOp, "v_raw", v_raw, 1, batch, seq_len, kv_slices));
    }
    LRT_TENSOR_RETURN_IF_ERROR(
        CheckMinBhwcShape(kOp, "q_norm", q_norm, 1, 1, 1, d_slices));
    if (!data.q_only) {
      LRT_TENSOR_RETURN_IF_ERROR(
          CheckMinBhwcShape(kOp, "k_norm", k_norm, 1, 1, 1, d_slices));
    }
    LRT_TENSOR_RETURN_IF_ERROR(
        CheckMinBhwcShape(kOp, "cos", cos, 1, 1, seq_len, rot_slices));
    LRT_TENSOR_RETURN_IF_ERROR(
        CheckMinBhwcShape(kOp, "sin", sin, 1, 1, seq_len, rot_slices));
    LRT_TENSOR_RETURN_IF_ERROR(CheckMinBhwcShape(kOp, "q_out", q_out, batch,
                                                 num_heads, seq_len, d_slices));
    if (data.gated_q_proj) {
      LRT_TENSOR_RETURN_IF_ERROR(CheckMinBhwcShape(kOp, "gate_out", gate_out, 1,
                                                   batch, seq_len, q_slices));
    }
    if (!data.q_only) {
      LRT_TENSOR_RETURN_IF_ERROR(CheckMinBhwcShape(
          kOp, "k_out", k_out, batch, num_kv_heads, seq_len, d_slices));
      LRT_TENSOR_RETURN_IF_ERROR(CheckMinBhwcShape(
          kOp, "v_out", v_out, batch, num_kv_heads, seq_len, d_slices));
      if (write_kv_cache) {
        LRT_TENSOR_RETURN_IF_ERROR(
            CheckMinBhwcShape(kOp, "kv_pos", kv_pos, 1, 1, 1, 1));
        LRT_TENSOR_RETURN_IF_ERROR(
            CheckMinBhwcShape(kOp, "k_cache_out", k_cache_out, batch,
                              num_kv_heads, data.kv_cache_capacity, d_slices));
        LRT_TENSOR_RETURN_IF_ERROR(
            CheckMinBhwcShape(kOp, "v_cache_out", v_cache_out, batch,
                              num_kv_heads, data.kv_cache_capacity, d_slices));
      }
    }
  }
  const int q_total_slices = (data.gated_q_proj ? 2 : 1) * num_heads * d_slices;
  const int k_slice_offset = k_in_q ? q_total_slices : 0;
  const int v_slice_offset =
      v_uses_k ? k_slice_offset
               : (v_in_q ? ((q_raw_slices >=
                             q_total_slices + 2 * num_kv_heads * d_slices)
                                ? (q_total_slices + num_kv_heads * d_slices)
                                : q_total_slices)
                         : 0);
  const std::string k_src_name = k_in_q ? "q_raw" : "k_raw";
  const std::string v_src_name =
      v_in_q ? "q_raw" : (v_in_k ? "k_raw" : "v_raw");

  std::vector<MlDriftTensorHandle> src_handles = {q_raw};
  if (!data.q_only) {
    if (!k_in_q) {
      src_handles.push_back(k_raw);
    }
    if (!v_in_q && !v_in_k) {
      src_handles.push_back(v_raw);
    }
    src_handles.insert(src_handles.end(), {q_norm, k_norm, cos, sin});
    if (write_kv_cache) {
      src_handles.push_back(kv_pos);
    }
  } else {
    src_handles.insert(src_handles.end(), {q_norm, cos, sin});
  }
  std::vector<MlDriftTensorHandle> dst_handles = {q_out};
  if (data.gated_q_proj) {
    dst_handles.push_back(gate_out);
  }
  if (!data.q_only) {
    dst_handles.push_back(k_out);
    dst_handles.push_back(v_out);
    if (write_kv_cache) {
      dst_handles.push_back(k_cache_out);
      dst_handles.push_back(v_cache_out);
    }
  }

  // WebGPU caps the storage buffers bound per shader stage (8 by spec). When
  // the fused kernel would exceed it, the V copy (and, if still needed, the
  // output gate copy) run as separate dispatches after a generic Q / K kernel.
  // Fused in-graph KV cache writes keep the fused kernel.
  const ml_drift::GpuInfo& prep_gpu_info = ctx.gpu_model_builder->gpu_info();
  const bool v_separate = !data.q_only && !v_in_q && !v_in_k;
  const int fused_buffers =
      static_cast<int>(src_handles.size() + dst_handles.size());
  const bool split_v =
      !data.q_only && !write_kv_cache &&
      ExceedsWebGpuStorageBufferLimit(prep_gpu_info, fused_buffers);
  const bool split_gate =
      split_v && data.gated_q_proj &&
      ExceedsWebGpuStorageBufferLimit(prep_gpu_info,
                                      fused_buffers - (v_separate ? 2 : 1));
  const auto drop_handle = [](std::vector<MlDriftTensorHandle>& handles,
                              const MlDriftTensorHandle& handle) {
    handles.erase(std::remove_if(handles.begin(), handles.end(),
                                 [&](const MlDriftTensorHandle& h) {
                                   return h.id == handle.id;
                                 }),
                  handles.end());
  };
  if (split_v) {
    if (v_separate) drop_handle(src_handles, v_raw);
    drop_handle(dst_handles, v_out);
  }
  if (split_gate) drop_handle(dst_handles, gate_out);
  const int prep_heads = split_v ? num_heads + num_kv_heads : total_heads;

  auto bind_prep_tensors = [&](FixedWorkgroupOp* prep_op) {
    prep_op->AddSrcTensor("q_raw", q_raw.tensor_desc);
    if (!data.q_only) {
      if (!k_in_q) {
        prep_op->AddSrcTensor("k_raw", k_raw.tensor_desc);
      }
      if (v_separate && !split_v) {
        prep_op->AddSrcTensor("v_raw", v_raw.tensor_desc);
      }
      prep_op->AddSrcTensor("q_norm", q_norm.tensor_desc);
      prep_op->AddSrcTensor("k_norm", k_norm.tensor_desc);
    } else {
      prep_op->AddSrcTensor("q_norm", q_norm.tensor_desc);
    }
    prep_op->AddSrcTensor("cos", cos.tensor_desc);
    prep_op->AddSrcTensor("sin", sin.tensor_desc);
    prep_op->AddDstTensor("q_out", q_out.tensor_desc);
    if (data.gated_q_proj && !split_gate) {
      prep_op->AddDstTensor("gate_out", gate_out.tensor_desc);
    }
    if (!data.q_only) {
      prep_op->AddDstTensor("k_out", k_out.tensor_desc);
      if (!split_v) {
        prep_op->AddDstTensor("v_out", v_out.tensor_desc);
      }
    }
    prep_op->args_.AddInt("num_heads", num_heads);
    if (!data.q_only) {
      prep_op->args_.AddInt("num_kv_heads", num_kv_heads);
      prep_op->args_.AddInt("k_slice_offset", k_slice_offset);
      if (!split_v) {
        prep_op->args_.AddInt("v_slice_offset", v_slice_offset);
      }
    }
    prep_op->args_.AddFloat("inv_dim", 1.0f / static_cast<float>(head_dim));
    prep_op->args_.AddFloat("eps", data.rms_norm_eps);
  };

  const ml_drift::GpuInfo& qkv_gpu_info = ctx.gpu_model_builder->gpu_info();
  const bool use_2d_coalesced =
      !GenericKernelRequested("LRT_QKV_PREP") && !write_kv_cache && !split_v &&
      !q_raw.tensor_desc.IsCC4Layout() && !q_out.tensor_desc.IsCC4Layout() &&
      seq_len >= 16 && d_slices >= 4 && half_rot_slices > 0 &&
      tail_rot_lanes == 0;

  if (use_2d_coalesced) {
    const int max_total = qkv_gpu_info.GetMaxWorkGroupTotalSize() > 0
                              ? qkv_gpu_info.GetMaxWorkGroupTotalSize()
                              : 256;
    const int max_x = qkv_gpu_info.GetMaxWorkGroupSizeForX() > 0
                          ? qkv_gpu_info.GetMaxWorkGroupSizeForX()
                          : 256;
    const int max_z = qkv_gpu_info.GetMaxWorkGroupSizeForZ() > 0
                          ? qkv_gpu_info.GetMaxWorkGroupSizeForZ()
                          : 64;
    int wg_x = (qkv_gpu_info.IsMali() || qkv_gpu_info.IsPowerVR() ||
                qkv_gpu_info.IsApiMetal())
                   ? 16
                   : (seq_len >= 32 ? 32 : 16);
    int wg_z = (qkv_gpu_info.IsMali() || qkv_gpu_info.IsPowerVR() ||
                qkv_gpu_info.IsApiMetal())
                   ? 4
                   : 8;
    wg_x = std::min(wg_x, max_x);
    wg_z = std::min({wg_z, max_z, d_slices});
    while (wg_x * wg_z > max_total && wg_z > 1) wg_z /= 2;
    while (wg_x * wg_z > max_total && wg_x > 1) wg_x /= 2;

    LRT_TENSOR_RETURN_IF_ERROR(CheckGridProductFitsInt(
        "GqaQkvPrep", "2d_coalesced y", total_heads, batch));
    auto prep_op = std::make_unique<FixedWorkgroupOp>(
        ::ml_drift::int3(seq_len, total_heads * batch, wg_z),
        ::ml_drift::int3(wg_x, 1, wg_z));
    bind_prep_tensors(prep_op.get());
    prep_op->args_.AddInt("total_heads", total_heads);

    std::string c = absl::StrCat(
        "\nMAIN_FUNCTION($0) {\n"
        "  __local float shared_sq[",
        wg_x, "][", wg_z + 1,
        "];\n"
        "  int t = ucl::GetGlobalId<0>();\n"
        "  int hb = ucl::GetGlobalId<1>();\n"
        "  int B = hb / args.total_heads;\n"
        "  int h = hb % args.total_heads;\n"
        "  int tx = ucl::GetLocalId<0>();\n"
        "  int tz = ucl::GetLocalId<2>();\n"
        "  bool is_active = (t < args.q_out.Width() && B < "
        "args.q_out.Batch());\n"
        "  if (is_active) {\n"
        "    args.q_out.SetBatchRef(B);\n");
    if (!data.q_only) {
      absl::StrAppend(&c,
                      "    args.k_out.SetBatchRef(B);\n"
                      "    args.v_out.SetBatchRef(B);\n");
    }
    absl::StrAppend(&c, "  }\n");

    // V-only heads (copied without RMSNorm) skip the reduction but still reach
    // the workgroup barrier: WGSL requires it in uniform control flow, so they
    // return after it.
    const bool v_copy_heads = !data.q_only && !data.value_rms_norm;
    if (v_copy_heads) {
      absl::StrAppend(&c,
                      "  bool lrt_v_only = h >= args.num_heads + "
                      "args.num_kv_heads;\n"
                      "  if (lrt_v_only) {\n"
                      "    if (is_active) {\n"
                      "      int hv = h - args.num_heads - args.num_kv_heads;\n"
                      "      int v_base = args.v_slice_offset + hv * ",
                      d_slices,
                      ";\n"
                      "      for (int s = tz; s < ",
                      d_slices, "; s += ", wg_z,
                      ") {\n"
                      "        args.v_out::type lrt_wv = args.",
                      v_src_name,
                      ".Read(t, B, v_base + s);\n"
                      "        args.v_out.Write(lrt_wv, t, hv, s);\n"
                      "      }\n"
                      "    }\n"
                      "  }\n");
    }

    absl::StrAppend(&c, "  float sum_sq = 0.0f;\n",
                    v_copy_heads ? "  if (is_active && !lrt_v_only) {\n"
                                 : "  if (is_active) {\n");
    auto append_q_pass1 = [&](absl::string_view indent) {
      if (data.gated_q_proj) {
        absl::StrAppend(
            &c, indent, "int q_base = (h * 2) * ", d_slices, ";\n", indent,
            "int g_base = (h * 2 + 1) * ", d_slices, ";\n", indent,
            "int g_out_base = h * ", d_slices, ";\n", indent,
            "for (int s = tz; s < ", d_slices, "; s += ", wg_z, ") {\n", indent,
            "  float4 xv = ucl::Convert<float4>(args.q_raw.Read(t, B, q_base + "
            "s));\n",
            indent, "  sum_sq += dot(xv, xv);\n", indent,
            "  args.gate_out.Write(args.q_raw.Read(t, B, g_base + s), t, B, "
            "g_out_base + s);\n",
            indent, "}\n");
      } else {
        absl::StrAppend(
            &c, indent, "int q_base = h * ", d_slices, ";\n", indent,
            "for (int s = tz; s < ", d_slices, "; s += ", wg_z, ") {\n", indent,
            "  float4 xv = ucl::Convert<float4>(args.q_raw.Read(t, B, q_base + "
            "s));\n",
            indent, "  sum_sq += dot(xv, xv);\n", indent, "}\n");
      }
    };
    if (data.q_only) {
      append_q_pass1("    ");
    } else if (!data.value_rms_norm) {
      absl::StrAppend(&c, "    if (h < args.num_heads) {\n");
      append_q_pass1("      ");
      absl::StrAppend(&c,
                      "    } else {\n"
                      "      int hk = h - args.num_heads;\n"
                      "      int k_base = args.k_slice_offset + hk * ",
                      d_slices, ";\n      for (int s = tz; s < ", d_slices,
                      "; s += ", wg_z,
                      ") {\n"
                      "        float4 xv = ucl::Convert<float4>(args.",
                      k_src_name,
                      ".Read(t, B, k_base + s));\n"
                      "        sum_sq += dot(xv, xv);\n"
                      "      }\n"
                      "    }\n");
    } else {
      absl::StrAppend(&c, "    if (h < args.num_heads) {\n");
      append_q_pass1("      ");
      absl::StrAppend(
          &c,
          "    } else if (h < args.num_heads + args.num_kv_heads) {\n"
          "      int hk = h - args.num_heads;\n"
          "      int k_base = args.k_slice_offset + hk * ",
          d_slices, ";\n      for (int s = tz; s < ", d_slices, "; s += ", wg_z,
          ") {\n"
          "        float4 xv = ucl::Convert<float4>(args.",
          k_src_name,
          ".Read(t, B, k_base + s));\n"
          "        sum_sq += dot(xv, xv);\n"
          "      }\n"
          "    } else {\n"
          "      int hv = h - args.num_heads - args.num_kv_heads;\n"
          "      int v_base = args.v_slice_offset + hv * ",
          d_slices, ";\n      for (int s = tz; s < ", d_slices, "; s += ", wg_z,
          ") {\n"
          "        float4 xv = ucl::Convert<float4>(args.",
          v_src_name,
          ".Read(t, B, v_base + s));\n"
          "        sum_sq += dot(xv, xv);\n"
          "      }\n"
          "    }\n");
    }
    absl::StrAppend(&c,
                    "  }\n"
                    "  shared_sq[tx][tz] = sum_sq;\n"
                    "  ucl::SyncThreads<WorkGroup, Local>();\n",
                    v_copy_heads ? "  if (!is_active || lrt_v_only) {\n"
                                 : "  if (!is_active) {\n",
                    "    return;\n"
                    "  }\n"
                    "  float total_sq = shared_sq[tx][0]");
    for (int z = 1; z < wg_z; ++z) {
      absl::StrAppend(&c, " + shared_sq[tx][", z, "]");
    }
    absl::StrAppend(&c,
                    ";\n  float inv_rms = "
                    "rsqrt(total_sq * args.inv_dim + args.eps);\n");

    if (!data.q_only && data.value_rms_norm) {
      absl::StrAppend(&c,
                      "  if (h >= args.num_heads + args.num_kv_heads) {\n"
                      "    int hv = h - args.num_heads - args.num_kv_heads;\n"
                      "    int v_base = args.v_slice_offset + hv * ",
                      d_slices, ";\n    for (int s = tz; s < ", d_slices,
                      "; s += ", wg_z,
                      ") {\n"
                      "      float4 xv = ucl::Convert<float4>(args.",
                      v_src_name,
                      ".Read(t, B, v_base + s)) * inv_rms;\n"
                      "      { args.v_out::type lrt_wv = "
                      "ucl::Convert<args.v_out::type>(xv); "
                      "args.v_out.Write(lrt_wv, t, hv, s); }\n"
                      "    }\n"
                      "    return;\n"
                      "  }\n");
    }

    auto append_norm_rope_write = [&](absl::string_view indent,
                                      absl::string_view src_name,
                                      absl::string_view norm_name,
                                      absl::string_view out_name,
                                      absl::string_view base_expr,
                                      absl::string_view head_expr) {
      absl::StrAppend(&c, indent, "int base_s = ", base_expr, ";\n");
      if (active_rot_slices > 0) {
        absl::StrAppend(
            &c, indent, "for (int s0 = tz; s0 < ", active_rot_slices,
            "; s0 += ", wg_z, ") {\n", indent, "  int s1 = s0 + ",
            half_rot_slices, ";\n", indent,
            "  float4 x0 = ucl::Convert<float4>(args.", src_name,
            ".Read(t, B, base_s + s0)) * inv_rms * ucl::Convert<float4>(args.",
            norm_name, ".Read(0, 0, s0));\n", indent,
            "  float4 x1 = ucl::Convert<float4>(args.", src_name,
            ".Read(t, B, base_s + s1)) * inv_rms * ucl::Convert<float4>(args.",
            norm_name, ".Read(0, 0, s1));\n", indent,
            "  float4 c0 = ucl::Convert<float4>(args.cos.Read(t, 0, s0));\n",
            indent,
            "  float4 sn0 = ucl::Convert<float4>(args.sin.Read(t, 0, s0));\n",
            indent,
            "  float4 c1 = ucl::Convert<float4>(args.cos.Read(t, 0, s1));\n",
            indent,
            "  float4 sn1 = ucl::Convert<float4>(args.sin.Read(t, 0, s1));\n",
            indent, "  float4 rx0 = x0 * c0 - x1 * sn0;\n", indent,
            "  float4 rx1 = x1 * c1 + x0 * sn1;\n", indent, "  { args.",
            out_name, "::type lrt_wv = ucl::Convert<args.", out_name,
            "::type>(rx0); args.", out_name, ".Write(lrt_wv, t, ", head_expr,
            ", s0); }\n", indent, "  { args.", out_name,
            "::type lrt_wv = ucl::Convert<args.", out_name,
            "::type>(rx1); args.", out_name, ".Write(lrt_wv, t, ", head_expr,
            ", s1); }\n", indent, "}\n");
      }
      if (active_rot_slices < half_rot_slices) {
        absl::StrAppend(
            &c, indent, "for (int s0 = ", active_rot_slices, " + tz; s0 < ",
            half_rot_slices, "; s0 += ", wg_z, ") {\n", indent,
            "  int s1 = s0 + ", half_rot_slices, ";\n", indent,
            "  float4 x0 = ucl::Convert<float4>(args.", src_name,
            ".Read(t, B, base_s + s0)) * inv_rms * ucl::Convert<float4>(args.",
            norm_name, ".Read(0, 0, s0));\n", indent,
            "  float4 x1 = ucl::Convert<float4>(args.", src_name,
            ".Read(t, B, base_s + s1)) * inv_rms * ucl::Convert<float4>(args.",
            norm_name, ".Read(0, 0, s1));\n", indent, "  { args.", out_name,
            "::type lrt_wv = ucl::Convert<args.", out_name,
            "::type>(x0); args.", out_name, ".Write(lrt_wv, t, ", head_expr,
            ", s0); }\n", indent, "  { args.", out_name,
            "::type lrt_wv = ucl::Convert<args.", out_name,
            "::type>(x1); args.", out_name, ".Write(lrt_wv, t, ", head_expr,
            ", s1); }\n", indent, "}\n");
      }
      if (rot_slices < d_slices) {
        absl::StrAppend(
            &c, indent, "for (int s = ", rot_slices, " + tz; s < ", d_slices,
            "; s += ", wg_z, ") {\n", indent,
            "  float4 xv = ucl::Convert<float4>(args.", src_name,
            ".Read(t, B, base_s + s)) * inv_rms * ucl::Convert<float4>(args.",
            norm_name, ".Read(0, 0, s));\n", indent, "  { args.", out_name,
            "::type lrt_wv = ucl::Convert<args.", out_name,
            "::type>(xv); args.", out_name, ".Write(lrt_wv, t, ", head_expr,
            ", s); }\n", indent, "}\n");
      }
    };

    const std::string q_base_expr =
        absl::StrCat(data.gated_q_proj ? "(h * 2) * " : "h * ", d_slices);
    if (data.q_only) {
      append_norm_rope_write("  ", "q_raw", "q_norm", "q_out", q_base_expr,
                             "h");
    } else {
      absl::StrAppend(&c, "  if (h < args.num_heads) {\n");
      append_norm_rope_write("    ", "q_raw", "q_norm", "q_out", q_base_expr,
                             "h");
      absl::StrAppend(&c, "  } else {\n    int hk = h - args.num_heads;\n");
      append_norm_rope_write(
          "    ", k_src_name, "k_norm", "k_out",
          absl::StrCat("args.k_slice_offset + hk * ", d_slices), "hk");
      absl::StrAppend(&c, "  }\n");
    }
    absl::StrAppend(&c, "}\n");
    prep_op->code_ = std::move(c);
    ctx.gpu_model_builder->AddGpuOperation(
        src_handles, dst_handles, std::move(prep_op), "gqa_qkv_prep_fused");
    return CheckGpuOpOk(ctx, op);
  }

  int fast_threads = 0;
  int fast_pairs = 0;
  int rot_threads = 0;
  int rot_second_threads = 0;
  std::string slice_index_decls;
  if (!GenericKernelRequested("LRT_QKV_PREP") && !split_v &&
      tail_rot_lanes == 0) {
    if (d_slices == 16 && rotary_dim == 64) {
      fast_threads = 8;
      fast_pairs = 1;
      rot_threads = std::min(8, active_rot_slices);
      slice_index_decls = "  int s0 = tid;\n  int s1 = tid + 8;\n";
    } else if (d_slices == 32 && rotary_dim == 128) {
      fast_threads = 16;
      fast_pairs = 1;
      rot_threads = std::min(16, active_rot_slices);
      slice_index_decls = "  int s0 = tid;\n  int s1 = tid + 16;\n";
    } else if (d_slices == 64 && (rotary_dim == 64 || rotary_dim == 256)) {
      fast_threads = 32;
      fast_pairs = 1;
      rot_threads = std::min((rotary_dim == 64) ? 8 : 32, active_rot_slices);
      slice_index_decls =
          (rotary_dim == 64)
              ? "  int s0 = (tid < 8) ? tid : (tid + 8);\n"
                "  int s1 = (tid < 8) ? (tid + 8) : (tid + 32);\n"
              : "  int s0 = tid;\n  int s1 = tid + 32;\n";
    } else if (d_slices == 128 && (rotary_dim == 128 || rotary_dim == 512)) {
      fast_threads = 32;
      fast_pairs = 2;
      rot_threads = std::min((rotary_dim == 128) ? 16 : 32, active_rot_slices);
      rot_second_threads =
          (rotary_dim == 512) ? std::max(0, active_rot_slices - 32) : 0;
      slice_index_decls =
          (rotary_dim == 128)
              ? "  int s0 = (tid < 16) ? tid : (tid + 16);\n"
                "  int s1 = (tid < 16) ? (tid + 16) : (tid + 32);\n"
                "  int s2 = tid + 64;\n  int s3 = tid + 96;\n"
              : "  int s0 = tid;\n  int s1 = tid + 64;\n"
                "  int s2 = tid + 32;\n  int s3 = tid + 96;\n";
    }
  }

  if (fast_threads > 0 &&
      !::ml_drift::IsValidWorkgroup(ctx.gpu_model_builder->gpu_info(),
                                    ::ml_drift::int3(fast_threads, 1, 1))) {
    fast_threads = 0;
  }

  LRT_TENSOR_RETURN_IF_ERROR(CheckGridProductFitsInt(
      "GqaQkvPrep", "x", fast_threads > 0 ? fast_threads : 1, seq_len, batch));

  if (fast_threads > 0) {
    const int spt = 2 * fast_pairs;
    auto prep_op = std::make_unique<FixedWorkgroupOp>(
        ::ml_drift::int3(fast_threads * seq_len * batch, total_heads, 1),
        ::ml_drift::int3(fast_threads, 1, 1));
    bind_prep_tensors(prep_op.get());

    std::string c = R"(
MAIN_FUNCTION($0) {
  int group_x = ucl::GetGroupId<0>();
  int t = group_x / args.q_out.Batch();
  int B = group_x % args.q_out.Batch();
  int h = ucl::GetGroupId<1>();
  int tid = ucl::GetLocalId<0>();
  args.q_out.SetBatchRef(B);
)";
    if (!data.q_only) {
      absl::StrAppend(&c, "  args.k_out.SetBatchRef(B);\n",
                      "  args.v_out.SetBatchRef(B);\n");
    }
    absl::StrAppend(&c, slice_index_decls);

    if (!data.q_only && !data.value_rms_norm) {
      absl::StrAppend(&c,
                      "  if (h >= args.num_heads + args.num_kv_heads) {\n"
                      "    int hv = h - args.num_heads - args.num_kv_heads;\n"
                      "    int v_base = args.v_slice_offset + hv * ",
                      d_slices, ";\n");
      for (int i = 0; i < spt; ++i) {
        absl::StrAppend(&c, "    { args.v_out::type lrt_wv = args.", v_src_name,
                        ".Read(t, B, v_base + s", i,
                        "); args.v_out.Write(lrt_wv, t, hv, s", i, "); }\n");
      }
      absl::StrAppend(&c, "    return;\n  }\n");
    }

    absl::StrAppend(&c, "  __local float shared_sq[", fast_threads, "];\n");
    for (int i = 0; i < spt; ++i) {
      absl::StrAppend(&c, "  float4 x", i, ";\n");
    }

    auto append_q_reads = [&](absl::string_view indent) {
      if (data.gated_q_proj) {
        absl::StrAppend(&c, indent, "int q_base = (h * 2) * ", d_slices, ";\n",
                        indent, "int g_base = (h * 2 + 1) * ", d_slices, ";\n",
                        indent, "int g_out_base = h * ", d_slices, ";\n");
        for (int i = 0; i < spt; ++i) {
          absl::StrAppend(
              &c, indent, "x", i,
              " = ucl::Convert<float4>(args.q_raw.Read(t, B, q_base + s", i,
              "));\n", indent,
              "args.gate_out.Write(args.q_raw.Read(t, B, g_base + s", i,
              "), t, B, g_out_base + s", i, ");\n");
        }
      } else {
        absl::StrAppend(&c, indent, "int q_base = h * ", d_slices, ";\n");
        for (int i = 0; i < spt; ++i) {
          absl::StrAppend(
              &c, indent, "x", i,
              " = ucl::Convert<float4>(args.q_raw.Read(t, B, q_base + s", i,
              "));\n");
        }
      }
    };

    if (data.q_only) {
      append_q_reads("  ");
    } else if (!data.value_rms_norm) {
      absl::StrAppend(&c, "  if (h < args.num_heads) {\n");
      append_q_reads("    ");
      absl::StrAppend(&c,
                      "  } else {\n"
                      "    int hk = h - args.num_heads;\n"
                      "    int k_base = args.k_slice_offset + hk * ",
                      d_slices, ";\n");
      for (int i = 0; i < spt; ++i) {
        absl::StrAppend(&c, "    x", i, " = ucl::Convert<float4>(args.",
                        k_src_name, ".Read(t, B, k_base + s", i, "));\n");
      }
      absl::StrAppend(&c, "  }\n");
    } else {
      absl::StrAppend(&c, "  if (h < args.num_heads) {\n");
      append_q_reads("    ");
      absl::StrAppend(&c,
                      "  } else if (h < args.num_heads + args.num_kv_heads) {\n"
                      "    int hk = h - args.num_heads;\n"
                      "    int k_base = args.k_slice_offset + hk * ",
                      d_slices, ";\n");
      for (int i = 0; i < spt; ++i) {
        absl::StrAppend(&c, "    x", i, " = ucl::Convert<float4>(args.",
                        k_src_name, ".Read(t, B, k_base + s", i, "));\n");
      }
      absl::StrAppend(&c,
                      "  } else {\n"
                      "    int hv = h - args.num_heads - args.num_kv_heads;\n"
                      "    int v_base = args.v_slice_offset + hv * ",
                      d_slices, ";\n");
      for (int i = 0; i < spt; ++i) {
        absl::StrAppend(&c, "    x", i, " = ucl::Convert<float4>(args.",
                        v_src_name, ".Read(t, B, v_base + s", i, "));\n");
      }
      absl::StrAppend(&c, "  }\n");
    }

    absl::StrAppend(&c, "  shared_sq[tid] = ");
    for (int i = 0; i < spt; ++i) {
      absl::StrAppend(&c, i == 0 ? "" : " + ", "dot(x", i, ", x", i, ")");
    }
    absl::StrAppend(&c, ";\n  ucl::SyncThreads<WorkGroup, Local>();\n");
    if (fast_threads == 32) {
      absl::StrAppend(
          &c,
          "  if (tid < 8) {\n"
          "    shared_sq[tid] += shared_sq[tid + 8] + shared_sq[tid + 16] + "
          "shared_sq[tid + 24];\n"
          "  }\n"
          "  ucl::SyncThreads<WorkGroup, Local>();\n"
          "  float sum_sq = shared_sq[0] + shared_sq[1] + shared_sq[2] + "
          "shared_sq[3] + shared_sq[4] + shared_sq[5] + shared_sq[6] + "
          "shared_sq[7];\n");
    } else if (fast_threads == 16) {
      absl::StrAppend(&c,
                      "  float sum_sq = 0.0f;\n"
                      "  for (int i = 0; i < 16; ++i) {\n"
                      "    sum_sq += shared_sq[i];\n"
                      "  }\n");
    } else {
      absl::StrAppend(
          &c,
          "  float sum_sq = shared_sq[0] + shared_sq[1] + shared_sq[2] + "
          "shared_sq[3] + shared_sq[4] + shared_sq[5] + shared_sq[6] + "
          "shared_sq[7];\n");
    }
    absl::StrAppend(&c,
                    "  float inv_rms = rsqrt(sum_sq * args.inv_dim + "
                    "args.eps);\n");

    if (!data.q_only && data.value_rms_norm) {
      absl::StrAppend(&c,
                      "  if (h >= args.num_heads + args.num_kv_heads) {\n"
                      "    int hv = h - args.num_heads - args.num_kv_heads;\n");
      for (int i = 0; i < spt; ++i) {
        absl::StrAppend(&c,
                        "    { args.v_out::type lrt_wv = "
                        "ucl::Convert<args.v_out::type>(x",
                        i, " * inv_rms); args.v_out.Write(lrt_wv, t, hv, s", i,
                        "); }\n");
      }
      absl::StrAppend(&c, "    return;\n  }\n");
    }

    if (data.q_only) {
      for (int i = 0; i < spt; ++i) {
        absl::StrAppend(
            &c, "  x", i, " = x", i,
            " * inv_rms * ucl::Convert<float4>(args.q_norm.Read(0, 0, s", i,
            "));\n");
      }
    } else {
      for (int i = 0; i < spt; ++i) {
        absl::StrAppend(&c, "  float4 w", i, ";\n");
      }
      absl::StrAppend(&c, "  if (h < args.num_heads) {\n");
      for (int i = 0; i < spt; ++i) {
        absl::StrAppend(&c, "    w", i,
                        " = ucl::Convert<float4>(args.q_norm.Read(0, 0, s", i,
                        "));\n");
      }
      absl::StrAppend(&c, "  } else {\n");
      for (int i = 0; i < spt; ++i) {
        absl::StrAppend(&c, "    w", i,
                        " = ucl::Convert<float4>(args.k_norm.Read(0, 0, s", i,
                        "));\n");
      }
      absl::StrAppend(&c, "  }\n");
      for (int i = 0; i < spt; ++i) {
        absl::StrAppend(&c, "  x", i, " = x", i, " * inv_rms * w", i, ";\n");
      }
    }

    auto append_rope_pair = [&](int i0, int i1, absl::string_view indent) {
      absl::StrAppend(
          &c, indent, "{\n", indent,
          "  float4 c0 = ucl::Convert<float4>(args.cos.Read(t, 0, s", i0,
          "));\n", indent,
          "  float4 sn0 = ucl::Convert<float4>(args.sin.Read(t, 0, s", i0,
          "));\n", indent,
          "  float4 c1 = ucl::Convert<float4>(args.cos.Read(t, 0, s", i1,
          "));\n", indent,
          "  float4 sn1 = ucl::Convert<float4>(args.sin.Read(t, 0, s", i1,
          "));\n", indent, "  float4 rx0 = x", i0, " * c0 - x", i1, " * sn0;\n",
          indent, "  float4 rx1 = x", i1, " * c1 + x", i0, " * sn1;\n", indent,
          "  x", i0, " = rx0;\n", indent, "  x", i1, " = rx1;\n", indent,
          "}\n");
    };
    if (rot_threads > 0) {
      if (rot_threads < fast_threads) {
        absl::StrAppend(&c, "  if (tid < ", rot_threads, ") {\n");
        append_rope_pair(0, 1, "    ");
        absl::StrAppend(&c, "  }\n");
      } else {
        append_rope_pair(0, 1, "  ");
      }
    }
    if (rot_second_threads > 0) {
      if (rot_second_threads < fast_threads) {
        absl::StrAppend(&c, "  if (tid < ", rot_second_threads, ") {\n");
        append_rope_pair(2, 3, "    ");
        absl::StrAppend(&c, "  }\n");
      } else {
        append_rope_pair(2, 3, "  ");
      }
    }

    if (data.q_only) {
      for (int i = 0; i < spt; ++i) {
        absl::StrAppend(
            &c,
            "  { args.q_out::type lrt_wv = ucl::Convert<args.q_out::type>(x", i,
            "); args.q_out.Write(lrt_wv, t, h, s", i, "); }\n");
      }
    } else {
      absl::StrAppend(&c, "  if (h < args.num_heads) {\n");
      for (int i = 0; i < spt; ++i) {
        absl::StrAppend(
            &c,
            "    { args.q_out::type lrt_wv = ucl::Convert<args.q_out::type>(x",
            i, "); args.q_out.Write(lrt_wv, t, h, s", i, "); }\n");
      }
      absl::StrAppend(&c, "  } else {\n    int hk = h - args.num_heads;\n");
      for (int i = 0; i < spt; ++i) {
        absl::StrAppend(
            &c,
            "    { args.k_out::type lrt_wv = ucl::Convert<args.k_out::type>(x",
            i, "); args.k_out.Write(lrt_wv, t, hk, s", i, "); }\n");
      }
      absl::StrAppend(&c, "  }\n");
    }
    absl::StrAppend(&c, "}\n");
    prep_op->code_ = std::move(c);
    if (write_kv_cache) {
      LRT_TENSOR_RETURN_IF_ERROR(AppendKvCacheWritesToQkvPrep(
          *prep_op, kv_pos, k_cache_out, v_cache_out, data.kv_cache_capacity,
          data.kv_cache_ring_buffer));
    }

    ctx.gpu_model_builder->AddGpuOperation(
        src_handles, dst_handles, std::move(prep_op), "gqa_qkv_prep_fused");
  } else {
    auto prep_op = std::make_unique<FixedWorkgroupOp>(
        ::ml_drift::int3(seq_len * batch, prep_heads, 1),
        ::ml_drift::int3(1, 1, 1));
    bind_prep_tensors(prep_op.get());
    prep_op->args_.AddInt("d_slices", d_slices);
    prep_op->args_.AddInt("rotary_dim", rotary_dim);
    prep_op->args_.AddInt("rot_slices", rot_slices);
    prep_op->args_.AddInt("half_rot_slices", half_rot_slices);
    prep_op->args_.AddInt("active_rot_slices", active_rot_slices);
    prep_op->args_.AddInt("rope_angles", rope_angles);

    std::string tail_mask_stmt;
    if (tail_rot_lanes == 1) {
      tail_mask_stmt = absl::StrCat(
          "if (s_pair == ", full_rot_slices,
          ") {\n"
          "            c_val = ucl::Init<float4>(c_val.x, 1.0f, 1.0f, 1.0f);\n"
          "            s_val = ucl::Init<float4>(s_val.x, 0.0f, 0.0f, 0.0f);\n"
          "          }");
    } else if (tail_rot_lanes == 2) {
      tail_mask_stmt = absl::StrCat(
          "if (s_pair == ", full_rot_slices,
          ") {\n"
          "            c_val = ucl::Init<float4>(c_val.x, c_val.y, 1.0f, "
          "1.0f);\n"
          "            s_val = ucl::Init<float4>(s_val.x, s_val.y, 0.0f, "
          "0.0f);\n"
          "          }");
    } else if (tail_rot_lanes == 3) {
      tail_mask_stmt = absl::StrCat(
          "if (s_pair == ", full_rot_slices,
          ") {\n"
          "            c_val = ucl::Init<float4>(c_val.x, c_val.y, c_val.z, "
          "1.0f);\n"
          "            s_val = ucl::Init<float4>(s_val.x, s_val.y, s_val.z, "
          "0.0f);\n"
          "          }");
    }

    std::string code = R"(
MAIN_FUNCTION($0) {
  int linear_xb = ucl::GetGlobalId<0>();
  int t = linear_xb / args.q_out.Batch();
  int B = linear_xb % args.q_out.Batch();
  int h = ucl::GetGlobalId<1>();
  if (t >= args.q_out.Width() || h >= TOTAL_HEADS_BOUND) {
    return;
  }
  args.q_out.SetBatchRef(B);
  KV_BATCH_REF_SETUP
  V_HEAD_SECTION

  float sum_sq = 0.0f;
  if (h < args.num_heads) {
    Q_LOOP_SUM_AND_GATE
    float inv_rms = rsqrt(sum_sq * args.inv_dim + args.eps);
    for (int s = 0; s < args.d_slices; ++s) {
      float4 x_val = ucl::Convert<float4>(args.q_raw.Read(t, B, q_base + s)) * inv_rms *
                     ucl::Convert<float4>(args.q_norm.Read(0, 0, s));
      if (s < args.rot_slices) {
        if (args.rotary_dim == 4) {
          if (args.rope_angles > 0) {
            float4 c_val = ucl::Convert<float4>(args.cos.Read(t, 0, s));
            float4 s_val = ucl::Convert<float4>(args.sin.Read(t, 0, s));
            if (args.rope_angles == 1) {
              c_val = ucl::Init<float4>(c_val.x, 1.0f, c_val.z, 1.0f);
              s_val = ucl::Init<float4>(s_val.x, 0.0f, s_val.z, 0.0f);
            }
            float4 rot_x = ucl::Init<float4>(-x_val.z, -x_val.w, x_val.x, x_val.y);
            x_val = x_val * c_val + rot_x * s_val;
          }
        } else if (s < args.active_rot_slices) {
          float4 c_val = ucl::Convert<float4>(args.cos.Read(t, 0, s));
          float4 s_val = ucl::Convert<float4>(args.sin.Read(t, 0, s));
          int s_pair = s;
          TAIL_MASK_STMT
          int ps = s + args.half_rot_slices;
          float4 p_val = ucl::Convert<float4>(args.q_raw.Read(t, B, q_base + ps)) * inv_rms *
                         ucl::Convert<float4>(args.q_norm.Read(0, 0, ps));
          x_val = x_val * c_val - p_val * s_val;
        } else if (s >= args.half_rot_slices &&
                   s < args.half_rot_slices + args.active_rot_slices) {
          float4 c_val = ucl::Convert<float4>(args.cos.Read(t, 0, s));
          float4 s_val = ucl::Convert<float4>(args.sin.Read(t, 0, s));
          int s_pair = s - args.half_rot_slices;
          TAIL_MASK_STMT
          int ps = s - args.half_rot_slices;
          float4 p_val = ucl::Convert<float4>(args.q_raw.Read(t, B, q_base + ps)) * inv_rms *
                         ucl::Convert<float4>(args.q_norm.Read(0, 0, ps));
          x_val = x_val * c_val + p_val * s_val;
        }
      }
      { args.q_out::type lrt_wv = ucl::Convert<args.q_out::type>(x_val); args.q_out.Write(lrt_wv, t, h, s); }
    }
  }
  K_HEAD_SECTION
}
)";
    const std::string q_loop_code =
        data.gated_q_proj && !split_gate
            ? R"(int q_base = (h * 2) * args.d_slices;
    int g_base = (h * 2 + 1) * args.d_slices;
    int g_out_base = h * args.d_slices;
    for (int s = 0; s < args.d_slices; ++s) {
      float4 v = ucl::Convert<float4>(args.q_raw.Read(t, B, q_base + s));
      sum_sq += dot(v, v);
      args.gate_out.Write(args.q_raw.Read(t, B, g_base + s), t, B, g_out_base + s);
    })"
        : data.gated_q_proj ? R"(int q_base = (h * 2) * args.d_slices;
    for (int s = 0; s < args.d_slices; ++s) {
      float4 v = ucl::Convert<float4>(args.q_raw.Read(t, B, q_base + s));
      sum_sq += dot(v, v);
    })"
                            : R"(int q_base = h * args.d_slices;
    for (int s = 0; s < args.d_slices; ++s) {
      float4 v = ucl::Convert<float4>(args.q_raw.Read(t, B, q_base + s));
      sum_sq += dot(v, v);
    })";
    const std::string v_head_section =
        data.q_only || split_v
            ? ""
            : (data.value_rms_norm
                   ? R"(if (h >= args.num_heads + args.num_kv_heads) {
    int hv = h - args.num_heads - args.num_kv_heads;
    int v_base = args.v_slice_offset + hv * args.d_slices;
    float v_sum_sq = 0.0f;
    for (int s = 0; s < args.d_slices; ++s) {
      float4 vv = ucl::Convert<float4>(args.V_SRC_NAME.Read(t, B, v_base + s));
      v_sum_sq += dot(vv, vv);
    }
    float v_inv_rms = rsqrt(v_sum_sq * args.inv_dim + args.eps);
    for (int s = 0; s < args.d_slices; ++s) {
      float4 vv = ucl::Convert<float4>(args.V_SRC_NAME.Read(t, B, v_base + s)) * v_inv_rms;
      { args.v_out::type lrt_wv = ucl::Convert<args.v_out::type>(vv); args.v_out.Write(lrt_wv, t, hv, s); }
    }
    return;
  })"
                   : R"(if (h >= args.num_heads + args.num_kv_heads) {
    int hv = h - args.num_heads - args.num_kv_heads;
    int v_base = args.v_slice_offset + hv * args.d_slices;
    for (int s = 0; s < args.d_slices; ++s) {
      { args.v_out::type lrt_wv = args.V_SRC_NAME.Read(t, B, v_base + s); args.v_out.Write(lrt_wv, t, hv, s); }
    }
    return;
  })");
    const std::string k_head_section = data.q_only ? "" : R"(else {
    int hk = h - args.num_heads;
    int k_base = args.k_slice_offset + hk * args.d_slices;
    for (int s = 0; s < args.d_slices; ++s) {
      float4 v = ucl::Convert<float4>(args.K_SRC_NAME.Read(t, B, k_base + s));
      sum_sq += dot(v, v);
    }
    float inv_rms = rsqrt(sum_sq * args.inv_dim + args.eps);
    for (int s = 0; s < args.d_slices; ++s) {
      float4 x_val = ucl::Convert<float4>(args.K_SRC_NAME.Read(t, B, k_base + s)) * inv_rms *
                     ucl::Convert<float4>(args.k_norm.Read(0, 0, s));
      if (s < args.rot_slices) {
        if (args.rotary_dim == 4) {
          if (args.rope_angles > 0) {
            float4 c_val = ucl::Convert<float4>(args.cos.Read(t, 0, s));
            float4 s_val = ucl::Convert<float4>(args.sin.Read(t, 0, s));
            if (args.rope_angles == 1) {
              c_val = ucl::Init<float4>(c_val.x, 1.0f, c_val.z, 1.0f);
              s_val = ucl::Init<float4>(s_val.x, 0.0f, s_val.z, 0.0f);
            }
            float4 rot_x = ucl::Init<float4>(-x_val.z, -x_val.w, x_val.x, x_val.y);
            x_val = x_val * c_val + rot_x * s_val;
          }
        } else if (s < args.active_rot_slices) {
          float4 c_val = ucl::Convert<float4>(args.cos.Read(t, 0, s));
          float4 s_val = ucl::Convert<float4>(args.sin.Read(t, 0, s));
          int s_pair = s;
          TAIL_MASK_STMT
          int ps = s + args.half_rot_slices;
          float4 p_val = ucl::Convert<float4>(args.K_SRC_NAME.Read(t, B, k_base + ps)) * inv_rms *
                         ucl::Convert<float4>(args.k_norm.Read(0, 0, ps));
          x_val = x_val * c_val - p_val * s_val;
        } else if (s >= args.half_rot_slices &&
                   s < args.half_rot_slices + args.active_rot_slices) {
          float4 c_val = ucl::Convert<float4>(args.cos.Read(t, 0, s));
          float4 s_val = ucl::Convert<float4>(args.sin.Read(t, 0, s));
          int s_pair = s - args.half_rot_slices;
          TAIL_MASK_STMT
          int ps = s - args.half_rot_slices;
          float4 p_val = ucl::Convert<float4>(args.K_SRC_NAME.Read(t, B, k_base + ps)) * inv_rms *
                         ucl::Convert<float4>(args.k_norm.Read(0, 0, ps));
          x_val = x_val * c_val + p_val * s_val;
        }
      }
      { args.k_out::type lrt_wv = ucl::Convert<args.k_out::type>(x_val); args.k_out.Write(lrt_wv, t, hk, s); }
    }
  })";
    absl::StrReplaceAll(
        {{"TOTAL_HEADS_BOUND",
          data.q_only ? "args.num_heads"
          : split_v   ? "(args.num_heads + args.num_kv_heads)"
                      : "(args.num_heads + 2 * args.num_kv_heads)"},
         {"KV_BATCH_REF_SETUP",
          data.q_only ? ""
          : split_v
              ? "args.k_out.SetBatchRef(B);"
              : "args.k_out.SetBatchRef(B);\n  args.v_out.SetBatchRef(B);"},
         {"V_HEAD_SECTION", v_head_section},
         {"K_HEAD_SECTION", k_head_section},
         {"Q_LOOP_SUM_AND_GATE", q_loop_code}},
        &code);
    absl::StrReplaceAll({{"K_SRC_NAME", k_src_name},
                         {"V_SRC_NAME", v_src_name},
                         {"TAIL_MASK_STMT", tail_mask_stmt}},
                        &code);
    prep_op->code_ = std::move(code);
    if (write_kv_cache) {
      LRT_TENSOR_RETURN_IF_ERROR(AppendKvCacheWritesToQkvPrep(
          *prep_op, kv_pos, k_cache_out, v_cache_out, data.kv_cache_capacity,
          data.kv_cache_ring_buffer));
    }

    ctx.gpu_model_builder->AddGpuOperation(
        src_handles, dst_handles, std::move(prep_op), "gqa_qkv_prep_fused");
  }

  if (split_v) {
    const MlDriftTensorHandle& v_src =
        v_in_q ? q_raw : (v_in_k ? k_raw : v_raw);
    std::unique_ptr<FixedWorkgroupOp> v_copy_op;
    if (data.value_rms_norm) {
      // One thread per (token, KV head): RMS-normalizes the head.
      v_copy_op = std::make_unique<FixedWorkgroupOp>(
          ::ml_drift::int3(seq_len * batch, num_kv_heads, 1),
          ::ml_drift::int3(1, 1, 1));
      v_copy_op->code_ = R"(
MAIN_FUNCTION($0) {
  int linear_xb = ucl::GetGlobalId<0>();
  int t = linear_xb / args.v_out.Batch();
  int B = linear_xb % args.v_out.Batch();
  int hv = ucl::GetGlobalId<1>();
  if (t >= args.v_out.Width() || hv >= args.v_out.Height()) {
    return;
  }
  args.v_out.SetBatchRef(B);
  int v_base = args.v_slice_offset + hv * args.d_slices;
  float v_sum_sq = 0.0f;
  for (int s = 0; s < args.d_slices; ++s) {
    float4 vv = ucl::Convert<float4>(args.v_src.Read(t, B, v_base + s));
    v_sum_sq += dot(vv, vv);
  }
  float v_inv_rms = rsqrt(v_sum_sq * args.inv_dim + args.eps);
  for (int s = 0; s < args.d_slices; ++s) {
    float4 vv = ucl::Convert<float4>(args.v_src.Read(t, B, v_base + s)) * v_inv_rms;
    args.v_out::type lrt_wv = ucl::Convert<args.v_out::type>(vv);
    args.v_out.Write(lrt_wv, t, hv, s);
  }
}
)";
      v_copy_op->args_.AddFloat("inv_dim", 1.0f / static_cast<float>(head_dim));
      v_copy_op->args_.AddFloat("eps", data.rms_norm_eps);
    } else {
      // One thread per output slice, grouped along the slice dimension (at
      // most 64, WebGPU's minimum `maxComputeWorkgroupSizeZ`).
      v_copy_op = std::make_unique<FixedWorkgroupOp>(
          ::ml_drift::int3(seq_len * batch, num_kv_heads, d_slices),
          ::ml_drift::int3(1, 1, std::min(d_slices, 64)));
      v_copy_op->code_ = R"(
MAIN_FUNCTION($0) {
  int linear_xb = ucl::GetGlobalId<0>();
  int t = linear_xb / args.v_out.Batch();
  int B = linear_xb % args.v_out.Batch();
  int hv = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (t >= args.v_out.Width() || hv >= args.v_out.Height() ||
      s >= args.d_slices) {
    return;
  }
  args.v_out.SetBatchRef(B);
  int v_base = args.v_slice_offset + hv * args.d_slices;
  args.v_out::type lrt_wv = args.v_src.Read(t, B, v_base + s);
  args.v_out.Write(lrt_wv, t, hv, s);
}
)";
    }
    v_copy_op->AddSrcTensor("v_src", v_src.tensor_desc);
    v_copy_op->AddDstTensor("v_out", v_out.tensor_desc);
    v_copy_op->args_.AddInt("v_slice_offset", v_slice_offset);
    v_copy_op->args_.AddInt("d_slices", d_slices);
    ctx.gpu_model_builder->AddGpuOperation(
        {v_src}, {v_out}, std::move(v_copy_op), "gqa_v_prep_split");
  }
  if (split_gate) {
    auto gate_copy_op = std::make_unique<FixedWorkgroupOp>(
        ::ml_drift::int3(seq_len * batch, num_heads, d_slices),
        ::ml_drift::int3(1, 1, std::min(d_slices, 64)));
    gate_copy_op->AddSrcTensor("q_raw", q_raw.tensor_desc);
    gate_copy_op->AddDstTensor("gate_out", gate_out.tensor_desc);
    gate_copy_op->args_.AddInt("d_slices", d_slices);
    gate_copy_op->args_.AddInt("num_heads", num_heads);
    // `gate_out` is rank-3 `[batch, seq, C]`, i.e. BHWC(1, batch, seq, C), so
    // the batch index lives in Height and `gate_out.Batch()` is always 1.
    gate_copy_op->args_.AddInt("batch_size", batch);
    gate_copy_op->code_ = R"(
MAIN_FUNCTION($0) {
  int linear_xb = ucl::GetGlobalId<0>();
  int t = linear_xb / args.batch_size;
  int B = linear_xb % args.batch_size;
  int h = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (t >= args.gate_out.Width() || h >= args.num_heads ||
      s >= args.d_slices) {
    return;
  }
  int g_base = (h * 2 + 1) * args.d_slices;
  int g_out_base = h * args.d_slices;
  args.gate_out::type lrt_wv = args.q_raw.Read(t, B, g_base + s);
  args.gate_out.Write(lrt_wv, t, B, g_out_base + s);
}
)";
    ctx.gpu_model_builder->AddGpuOperation(
        {q_raw}, {gate_out}, std::move(gate_copy_op), "gqa_gate_prep_split");
  }

  return CheckGpuOpOk(ctx, op);
}

// ============================================================================
// 3. GqaSdpaGateOperation
// ============================================================================

absl::Status OpMixin<GqaSdpaGateOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(const GqaSdpaGateOperation& data,
                              op.As<GqaSdpaGateOperation>());
  const int expected_inputs = 3 + (data.has_cache ? 2 : 0) + 1 +
                              (data.has_gate ? 1 : 0) +
                              (data.inline_q_prep ? 3 : 0);
  if (op.inputs.size() != expected_inputs) {
    return absl::InvalidArgumentError(
        absl::StrCat("GqaSdpaGate expects ", expected_inputs, " inputs, got ",
                     op.inputs.size()));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto out, GetTensorHandle(ctx, outputs[0]));

  size_t idx = 0;
  LRT_TENSOR_ASSIGN_OR_RETURN(auto q, GetTensorHandle(ctx, op.inputs[idx++]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto k, GetTensorHandle(ctx, op.inputs[idx++]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto v, GetTensorHandle(ctx, op.inputs[idx++]));
  MlDriftTensorHandle k_cache;
  MlDriftTensorHandle v_cache;
  if (data.has_cache) {
    LRT_TENSOR_ASSIGN_OR_RETURN(k_cache,
                                GetTensorHandle(ctx, op.inputs[idx++]));
    LRT_TENSOR_ASSIGN_OR_RETURN(v_cache,
                                GetTensorHandle(ctx, op.inputs[idx++]));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(auto mask,
                              GetTensorHandle(ctx, op.inputs[idx++]));
  MlDriftTensorHandle gate;
  if (data.has_gate) {
    LRT_TENSOR_ASSIGN_OR_RETURN(gate, GetTensorHandle(ctx, op.inputs[idx++]));
  }
  MlDriftTensorHandle q_norm;
  MlDriftTensorHandle cos;
  MlDriftTensorHandle sin;
  if (data.inline_q_prep) {
    LRT_TENSOR_ASSIGN_OR_RETURN(q_norm, GetTensorHandle(ctx, op.inputs[idx++]));
    LRT_TENSOR_ASSIGN_OR_RETURN(cos, GetTensorHandle(ctx, op.inputs[idx++]));
    LRT_TENSOR_ASSIGN_OR_RETURN(sin, GetTensorHandle(ctx, op.inputs[idx++]));
  }

  const auto q_shape = q.tensor_desc.GetBHWCShape();
  const int batch =
      data.inline_q_prep ? k.tensor_desc.GetBHWCShape().b : q_shape.b;
  const int num_heads = data.num_heads;
  const int num_kv_heads = data.num_kv_heads;
  const int seq_len = q_shape.w;
  const int head_dim = data.head_dim;
  if (num_kv_heads <= 0 || num_heads <= 0 || num_heads % num_kv_heads != 0 ||
      head_dim <= 0 || head_dim % 4 != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid GqaSdpaGate dimensions: num_heads=", num_heads,
                     ", num_kv_heads=", num_kv_heads, ", head_dim=", head_dim));
  }
  const int gqa_ratio = num_heads / num_kv_heads;
  const int d_slices = head_dim / 4;
  const int cache_len =
      data.has_cache ? k_cache.tensor_desc.GetBHWCShape().w : 0;
  const int k_len = k.tensor_desc.GetBHWCShape().w;
  const int64_t kv_len64 = int64_t{cache_len} + k_len;
  if (batch <= 0 || seq_len <= 0 || cache_len < 0 || k_len < 0 ||
      kv_len64 <= 0 || kv_len64 + 3 > std::numeric_limits<int>::max()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Invalid GqaSdpaGate sizes: batch=", batch, ", seq_len=", seq_len,
        ", cache_len=", cache_len, ", k_len=", k_len));
  }
  const int kv_len = static_cast<int>(kv_len64);
  {
    // The ranges that the kernels below read and write.
    constexpr absl::string_view kOp = "GqaSdpaGate";
    const int64_t out_slices = int64_t{num_heads} * d_slices;
    if (data.inline_q_prep) {
      LRT_TENSOR_RETURN_IF_ERROR(
          CheckMinBhwcShape(kOp, "q", q, 1, batch, seq_len, out_slices));
      LRT_TENSOR_RETURN_IF_ERROR(
          CheckMinBhwcShape(kOp, "q_norm", q_norm, 1, 1, 1, d_slices));
      const int rot_dim = (data.rotary_dim <= 0 || data.rotary_dim > head_dim)
                              ? head_dim
                              : data.rotary_dim;
      if (rot_dim % 8 != 0) {
        return absl::InvalidArgumentError(
            absl::StrCat("Invalid GqaSdpaGate inline_q_prep rotary_dim=",
                         rot_dim, " (must be a multiple of 8)"));
      }
      if (!(data.rope_proportion >= 0.0f && data.rope_proportion <= 1.0f)) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Invalid GqaSdpaGate inline_q_prep rope_proportion=",
            data.rope_proportion));
      }
      const int rot_slices = rot_dim / 4;
      LRT_TENSOR_RETURN_IF_ERROR(
          CheckMinBhwcShape(kOp, "cos", cos, 1, 1, seq_len, rot_slices));
      LRT_TENSOR_RETURN_IF_ERROR(
          CheckMinBhwcShape(kOp, "sin", sin, 1, 1, seq_len, rot_slices));
    } else {
      LRT_TENSOR_RETURN_IF_ERROR(
          CheckMinBhwcShape(kOp, "q", q, batch, num_heads, seq_len, d_slices));
    }
    LRT_TENSOR_RETURN_IF_ERROR(
        CheckMinBhwcShape(kOp, "k", k, batch, num_kv_heads, k_len, d_slices));
    LRT_TENSOR_RETURN_IF_ERROR(
        CheckMinBhwcShape(kOp, "v", v, batch, num_kv_heads, k_len, d_slices));
    // The kernels split their X work groups into (KV split, batch) with
    // `args.k.Batch()`, so `k` must have exactly `batch` batches.
    if (k.tensor_desc.GetBHWCShape().b != batch) {
      return absl::InvalidArgumentError(
          absl::StrCat(kOp, ": k has ", k.tensor_desc.GetBHWCShape().b,
                       " batches, expected ", batch));
    }
    if (data.has_cache) {
      LRT_TENSOR_RETURN_IF_ERROR(CheckMinBhwcShape(
          kOp, "k_cache", k_cache, batch, num_kv_heads, cache_len, d_slices));
      LRT_TENSOR_RETURN_IF_ERROR(CheckMinBhwcShape(
          kOp, "v_cache", v_cache, batch, num_kv_heads, cache_len, d_slices));
    }
    LRT_TENSOR_RETURN_IF_ERROR(CheckMinBhwcShape(
        kOp, "mask", mask, 1, 1, seq_len, ml_drift::DivideRoundUp(kv_len, 4)));
    const int mask_batch = mask.tensor_desc.GetBHWCShape().b;
    if (mask_batch != batch &&
        !(mask_batch == 1 &&
          !mask.tensor_desc.HasAxis(ml_drift::Axis::kBatch))) {
      return absl::InvalidArgumentError(absl::StrCat(
          kOp, ": mask has ", mask_batch, " batches (has_batch_axis=",
          mask.tensor_desc.HasAxis(ml_drift::Axis::kBatch), "), expected ",
          batch, " or unbatched 1"));
    }
    if (data.has_gate) {
      LRT_TENSOR_RETURN_IF_ERROR(
          CheckMinBhwcShape(kOp, "gate", gate, 1, batch, seq_len, out_slices));
    }
    LRT_TENSOR_RETURN_IF_ERROR(
        CheckMinBhwcShape(kOp, "out", out, 1, batch, seq_len, out_slices));
  }

  // Materialize `inline_q_prep` Q before any SDPA kernel selection unless
  // `AddDecodeSdpaHead128` will fuse the Q prep, so every other kernel reads
  // regular `[batch, num_heads, seq_len, head_dim]` Q.
  bool inline_q = data.inline_q_prep;
  if (inline_q &&
      !FusesInlineQPrepInDecodeSdpaHead128(ctx.gpu_model_builder->gpu_info(),
                                           data, seq_len, d_slices)) {
    const auto& gpu_info = ctx.gpu_model_builder->gpu_info();
    if ((d_slices & (d_slices - 1)) != 0 ||
        d_slices > gpu_info.GetMaxWorkGroupSizeForX() ||
        d_slices > gpu_info.GetMaxWorkGroupTotalSize()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "GqaSdpaGate inline_q_prep requires power-of-2 head_dim/4 within "
          "workgroup limits, got d_slices=",
          d_slices));
    }
    LRT_TENSOR_RETURN_IF_ERROR(CheckGridProductFitsInt(
        "GqaSdpaGate", "inline_q_prep x", d_slices, seq_len, batch));
    q = AddInlineQPrep(ctx, data, q, q_norm, cos, sin, batch, seq_len);
    inline_q = false;
  }

  // Helper snippets for reading K and V from `[k_cache; k]` and `[v_cache; v]`.
  const std::string set_cache_batch_ref =
      data.has_cache
          ? "args.k_cache.SetBatchRef(B);\n  args.v_cache.SetBatchRef(B);"
          : "";
  const auto build_slice_decls = [](int spt, absl::string_view q_row) {
    std::string decls;
    for (int u = 0; u < spt; ++u) {
      if (u == 0) {
        absl::StrAppend(&decls, "  int s0 = tid;\n");
      } else {
        absl::StrAppend(&decls, "  int s", u, " = tid + ", u * 32, ";\n");
      }
    }
    for (int u = 0; u < spt; ++u) {
      absl::StrAppend(&decls, "  float4 q", u,
                      " = ucl::Convert<float4>(args.q.Read(", q_row, ", h_q, s",
                      u, ")) * args.scale;\n");
    }
    for (int u = 0; u < spt; ++u) {
      absl::StrAppend(&decls, "  float4 acc", u,
                      " = ucl::Init<float4>(0.0f);\n");
    }
    return decls;
  };
  const auto build_read_slices = [&](absl::string_view prefix,
                                     absl::string_view cache_name,
                                     absl::string_view cur_name, int spt) {
    std::string s;
    for (int u = 0; u < spt; ++u) {
      absl::StrAppend(&s, u == 0 ? "" : " ", "float4 ", prefix, u, ";");
    }
    absl::StrAppend(&s, "\n");
    if (data.has_cache) {
      absl::StrAppend(&s, "      if (k_idx < args.cache_len) {\n");
      for (int u = 0; u < spt; ++u) {
        absl::StrAppend(&s, "        ", prefix, u,
                        " = ucl::Convert<float4>(args.", cache_name,
                        ".Read(k_idx, h_kv, s", u, "));\n");
      }
      absl::StrAppend(&s,
                      "      } else {\n"
                      "        int local_k = k_idx - args.cache_len;\n");
      for (int u = 0; u < spt; ++u) {
        absl::StrAppend(&s, "        ", prefix, u,
                        " = ucl::Convert<float4>(args.", cur_name,
                        ".Read(local_k, h_kv, s", u, "));\n");
      }
      absl::StrAppend(&s, "      }");
    } else {
      for (int u = 0; u < spt; ++u) {
        absl::StrAppend(&s, u == 0 ? "      " : "      ", prefix, u,
                        " = ucl::Convert<float4>(args.", cur_name,
                        ".Read(k_idx, h_kv, s", u, "));",
                        u + 1 < spt ? "\n" : "");
      }
    }
    return s;
  };
  const auto build_dot_expr = [](int spt) {
    std::string s;
    for (int u = 0; u < spt; ++u) {
      absl::StrAppend(&s, u == 0 ? "" : " + ", "dot(q", u, ", k", u, ")");
    }
    return s;
  };
  const auto build_alpha_scale = [](int spt) {
    std::string s;
    for (int u = 0; u < spt; ++u) {
      absl::StrAppend(&s, "    acc", u, " *= alpha;\n");
    }
    return s;
  };
  const auto build_v_accum = [](int spt, absl::string_view p_comp) {
    std::string s;
    for (int u = 0; u < spt; ++u) {
      absl::StrAppend(&s, "      acc", u, " += ", p_comp, " * v", u,
                      u + 1 < spt ? ";\n" : ";");
    }
    return s;
  };
  const auto build_out_epilogue = [&](int spt, absl::string_view t_q_expr) {
    std::string s;
    for (int u = 0; u < spt; ++u) {
      absl::StrAppend(&s, "  float4 out", u, " = acc", u, " * inv_l;\n");
    }
    absl::StrAppend(&s, "  int out_base = h_q * ", d_slices, ";\n");
    if (data.has_gate) {
      for (int u = 0; u < spt; ++u) {
        absl::StrAppend(&s, "  float4 g", u,
                        " = ucl::Convert<float4>(args.gate.Read(", t_q_expr,
                        ", B, out_base + s", u, "));\n");
      }
      for (int u = 0; u < spt; ++u) {
        absl::StrAppend(&s, "  out", u, " = out", u,
                        " / (ucl::Init<float4>(1.0f) + exp(-g", u, "));\n");
      }
    }
    for (int u = 0; u < spt; ++u) {
      absl::StrAppend(&s,
                      "  { args.out::type lrt_wv = "
                      "ucl::Convert<args.out::type>(out",
                      u, "); args.out.Write(lrt_wv, ", t_q_expr,
                      ", B, out_base + s", u, "); }\n");
    }
    return s;
  };

  const std::string read_k_slice_16 =
      data.has_cache
          ? R"(k0 = (k_idx < args.cache_len)
                  ? ucl::Convert<float4>(args.k_cache.Read(k_idx, h_kv, s0))
                  : ucl::Convert<float4>(args.k.Read(k_idx - args.cache_len, h_kv, s0));)"
          : R"(k0 = ucl::Convert<float4>(args.k.Read(k_idx, h_kv, s0));)";

  const std::string read_v_slice_16 =
      data.has_cache
          ? R"(v0 = (k_idx < args.cache_len)
                  ? ucl::Convert<float4>(args.v_cache.Read(k_idx, h_kv, s0))
                  : ucl::Convert<float4>(args.v.Read(k_idx - args.cache_len, h_kv, s0));)"
          : R"(v0 = ucl::Convert<float4>(args.v.Read(k_idx, h_kv, s0));)";

  const std::string apply_gate_16 =
      data.has_gate
          ? R"(float4 g0 = ucl::Convert<float4>(args.gate.Read(t_q, B, out_base + s0));
  out0 = out0 / (ucl::Init<float4>(1.0f) + exp(-g0));)"
          : "";

  // Decode for head_dim == 128, 256, or 512 (`d_slices` in {32, 64, 128}):
  // workgroup-wide (`d_slices` threads, `spt = 1`) on OpenCL Adreno/Mali for
  // `head_dim >= 256` (avoids per-thread register spill across barriers), and
  // 32-lane `GenerateDecodeSdpaHead128Code` otherwise.
  const char* decode_env = std::getenv("LRT_SDPA_DECODE");
  const absl::string_view decode_mode = decode_env != nullptr
                                            ? absl::string_view(decode_env)
                                            : absl::string_view();
  const bool force_wg_wide = decode_mode == "wg_wide";
  const bool force_d128 = decode_mode == "d128";
  const bool force_generic = decode_mode == "generic";
  const bool wg_wide_valid = ::ml_drift::IsValidWorkgroup(
      ctx.gpu_model_builder->gpu_info(), ::ml_drift::int3(d_slices, 1, 1));
  const bool use_decode_wg_wide =
      wg_wide_valid &&
      (force_wg_wide ||
       (!force_d128 && !force_generic &&
        SupportsDecodeSdpaWgWide(ctx.gpu_model_builder->gpu_info(), d_slices)));
  if ((d_slices == 32 || d_slices == 64 || d_slices == 128) && seq_len == 1 &&
      num_kv_heads > 0 && num_heads % num_kv_heads == 0 && use_decode_wg_wide) {
    LRT_TENSOR_RETURN_IF_ERROR(
        AddDecodeSdpaWgWide(ctx, data, q, k, v, k_cache, v_cache, mask, gate,
                            out, batch, cache_len, kv_len, d_slices));
    RecordSdpaDecision(ctx, "decode_wg_wide");
    return CheckGpuOpOk(ctx, op);
  }
  const bool wg32_valid = ::ml_drift::IsValidWorkgroup(
      ctx.gpu_model_builder->gpu_info(), ::ml_drift::int3(32, 1, 1));
  const bool supports_decode_d128 =
      SupportsDecodeSdpaHead128(ctx.gpu_model_builder->gpu_info());
  const bool use_decode_d128 =
      wg32_valid && (force_d128 || (!force_generic && supports_decode_d128));
  const char* verify_decode_env = std::getenv("LRT_SDPA_VERIFY_DECODE_PATH");
  const bool use_verify_decode_path =
      verify_decode_env == nullptr ||
      absl::string_view(verify_decode_env) != "0";
  const bool eligible_decode_d128 =
      seq_len == 1 ||
      (seq_len >= 2 && seq_len <= 8 && !inline_q && !use_decode_wg_wide &&
       use_verify_decode_path && !GenericKernelRequested("LRT_SDPA_SPLIT_KV") &&
       (data.has_cache || kv_len >= 128));
  if ((d_slices == 32 || d_slices == 64 || d_slices == 128) &&
      eligible_decode_d128 && num_kv_heads > 0 &&
      num_heads % num_kv_heads == 0 && use_decode_d128) {
    LRT_TENSOR_RETURN_IF_ERROR(AddDecodeSdpaHead128(
        ctx, data, q, k, v, k_cache, v_cache, mask, gate, out, batch, cache_len,
        kv_len, d_slices, inline_q, inline_q ? &q_norm : nullptr,
        inline_q ? &cos : nullptr, inline_q ? &sin : nullptr, seq_len));
    return CheckGpuOpOk(ctx, op);
  }
  if (inline_q) {
    return absl::InternalError(
        "GqaSdpaGate: inline Q prep requires the 32-lane decode SDPA kernel");
  }

  // Flash-Decoding Split-KV path (`seq_len <= 8`, `d_slices` in {32, 64, 128},
  // `kv_len >= 128`): partitions KV across 8 32-lane workgroups per (query row,
  // query head) and reduces in FP32 in a lightweight second pass. Short
  // multi-token passes (speculative verify) take it too: each query row skips
  // its masked blocks.
  if (wg32_valid && (d_slices == 32 || d_slices == 64 || d_slices == 128) &&
      seq_len >= 1 && seq_len <= 8 && kv_len >= 128 &&
      !GenericKernelRequested("LRT_SDPA_SPLIT_KV")) {
    constexpr int kSplitK = 8;
    const int spt = d_slices / 32;
    const int num_blocks = ml_drift::DivideRoundUp(kv_len, 4);
    const int blocks_per_part = (num_blocks + kSplitK - 1) / kSplitK;
    LRT_TENSOR_RETURN_IF_ERROR(CheckGridProductFitsInt(
        "GqaSdpaGate", "split_kv x", 32, kSplitK, batch));

    auto partial_out = ctx.gpu_model_builder->AddTensor(
        ml_drift::BHWC(batch, num_heads * seq_len, kSplitK, head_dim),
        ml_drift::DataType::kFloat32);
    auto partial_ml = ctx.gpu_model_builder->AddTensor(
        ml_drift::BHWC(batch, num_heads * seq_len, kSplitK, 4),
        ml_drift::DataType::kFloat32);

    auto split_op = std::make_unique<FixedWorkgroupOp>(
        ::ml_drift::int3(32 * kSplitK * batch, num_heads, seq_len),
        ::ml_drift::int3(32, 1, 1));
    split_op->AddSrcTensor("q", q.tensor_desc);
    split_op->AddSrcTensor("k", k.tensor_desc);
    split_op->AddSrcTensor("v", v.tensor_desc);
    if (data.has_cache) {
      split_op->AddSrcTensor("k_cache", k_cache.tensor_desc);
      split_op->AddSrcTensor("v_cache", v_cache.tensor_desc);
    }
    split_op->AddSrcTensor("mask", mask.tensor_desc);
    split_op->AddDstTensor("partial_out", partial_out.tensor_desc);
    split_op->AddDstTensor("partial_ml", partial_ml.tensor_desc);
    split_op->args_.AddInt("cache_len", cache_len);
    split_op->args_.AddInt("kv_len", kv_len);
    split_op->args_.AddInt("num_blocks", num_blocks);
    split_op->args_.AddInt("blocks_per_part", blocks_per_part);
    split_op->args_.AddInt("gqa_ratio", gqa_ratio);
    split_op->args_.AddInt("num_heads", num_heads);
    split_op->args_.AddFloat("scale", data.scale);

    std::string write_partial_out;
    for (int u = 0; u < spt; ++u) {
      absl::StrAppend(&write_partial_out,
                      "  { args.partial_out::type lrt_wv = "
                      "ucl::Convert<args.partial_out::type>(acc",
                      u, "); args.partial_out.Write(lrt_wv, part, h_row, s", u,
                      "); }\n");
    }

    std::string split_code = R"(
MAIN_FUNCTION($0) {
  int group_x = ucl::GetGroupId<0>();
  int part = group_x / args.q.Batch();
  int B = group_x % args.q.Batch();
  int h_q = ucl::GetGroupId<1>();
  int t_q = ucl::GetGroupId<2>();
  // Partial rows are `t_q * num_heads + h_q`.
  int h_row = t_q * args.num_heads + h_q;
  int h_kv = h_q / args.gqa_ratio;
  int tid = ucl::GetLocalId<0>();
  args.q.SetBatchRef(B);
  args.k.SetBatchRef(B);
  args.v.SetBatchRef(B);
  args.mask.SetBatchRef(min(B, args.mask.Batch() - 1));
  SET_CACHE_BATCH_REF
  args.partial_out.SetBatchRef(B);
  args.partial_ml.SetBatchRef(B);

SLICE_DECLS  float m_i = -1e30f;
  float l_i = 0.0f;

  __local float4 shared_dots[32];

  int b_start = part * args.blocks_per_part;
  int b_end = min(args.num_blocks, b_start + args.blocks_per_part);

  for (int b_idx = b_start; b_idx < b_end; ++b_idx) {
    int j_base = b_idx * 4;
    float4 m_vec = ucl::Convert<float4>(args.mask.Read(t_q, 0, b_idx));
    if (j_base + 0 >= args.kv_len) m_vec.x = -1e30f;
    if (j_base + 1 >= args.kv_len) m_vec.y = -1e30f;
    if (j_base + 2 >= args.kv_len) m_vec.z = -1e30f;
    if (j_base + 3 >= args.kv_len) m_vec.w = -1e30f;

    float block_max_mask = max(max(m_vec.x, m_vec.y), max(m_vec.z, m_vec.w));
    if (block_max_mask < -1e4f) {
      continue;
    }

    float4 my_dots = ucl::Init<float4>(0.0f);
    if (m_vec.x >= -1e4f) {
      int k_idx = j_base + 0;
      READ_K_SLICES
      my_dots.x = DOT_EXPR;
    }
    if (m_vec.y >= -1e4f) {
      int k_idx = j_base + 1;
      READ_K_SLICES
      my_dots.y = DOT_EXPR;
    }
    if (m_vec.z >= -1e4f) {
      int k_idx = j_base + 2;
      READ_K_SLICES
      my_dots.z = DOT_EXPR;
    }
    if (m_vec.w >= -1e4f) {
      int k_idx = j_base + 3;
      READ_K_SLICES
      my_dots.w = DOT_EXPR;
    }

    shared_dots[tid] = my_dots;
    ucl::SyncThreads<WorkGroup, Local>();
    if (tid < 8) {
      shared_dots[tid] += shared_dots[tid + 8] + shared_dots[tid + 16] + shared_dots[tid + 24];
    }
    ucl::SyncThreads<WorkGroup, Local>();
    float4 scores = (shared_dots[0] + shared_dots[1] + shared_dots[2] + shared_dots[3] +
                     shared_dots[4] + shared_dots[5] + shared_dots[6] + shared_dots[7]) + m_vec;
    ucl::SyncThreads<WorkGroup, Local>();

    float block_max = max(max(scores.x, scores.y), max(scores.z, scores.w));
    float m_new = max(m_i, block_max);
    float alpha = exp(m_i - m_new);
    float px = (m_vec.x >= -1e4f) ? exp(scores.x - m_new) : 0.0f;
    float py = (m_vec.y >= -1e4f) ? exp(scores.y - m_new) : 0.0f;
    float pz = (m_vec.z >= -1e4f) ? exp(scores.z - m_new) : 0.0f;
    float pw = (m_vec.w >= -1e4f) ? exp(scores.w - m_new) : 0.0f;
    float4 p = ucl::Init<float4>(px, py, pz, pw);

ALPHA_SCALE    l_i = l_i * alpha + p.x + p.y + p.z + p.w;
    m_i = m_new;

    if (p.x > 0.0f) {
      int k_idx = j_base + 0;
      READ_V_SLICES
V_ACCUM_X
    }
    if (p.y > 0.0f) {
      int k_idx = j_base + 1;
      READ_V_SLICES
V_ACCUM_Y
    }
    if (p.z > 0.0f) {
      int k_idx = j_base + 2;
      READ_V_SLICES
V_ACCUM_Z
    }
    if (p.w > 0.0f) {
      int k_idx = j_base + 3;
      READ_V_SLICES
V_ACCUM_W
    }
  }

WRITE_PARTIAL_OUT  if (tid == 0) {
    float4 ml = ucl::Init<float4>(m_i, l_i, 0.0f, 0.0f);
    args.partial_ml.Write(ucl::Convert<args.partial_ml::type>(ml), part, h_row, 0);
  }
}
)";
    absl::StrReplaceAll(
        {{"SET_CACHE_BATCH_REF", set_cache_batch_ref},
         {"SLICE_DECLS", build_slice_decls(spt, "t_q")},
         {"READ_K_SLICES", build_read_slices("k", "k_cache", "k", spt)},
         {"DOT_EXPR", build_dot_expr(spt)},
         {"ALPHA_SCALE", build_alpha_scale(spt)},
         {"READ_V_SLICES", build_read_slices("v", "v_cache", "v", spt)},
         {"V_ACCUM_X", build_v_accum(spt, "p.x")},
         {"V_ACCUM_Y", build_v_accum(spt, "p.y")},
         {"V_ACCUM_Z", build_v_accum(spt, "p.z")},
         {"V_ACCUM_W", build_v_accum(spt, "p.w")},
         {"WRITE_PARTIAL_OUT", write_partial_out}},
        &split_code);
    split_op->code_ = std::move(split_code);

    std::vector<MlDriftTensorHandle> split_srcs = {q, k, v};
    if (data.has_cache) {
      split_srcs.push_back(k_cache);
      split_srcs.push_back(v_cache);
    }
    split_srcs.push_back(mask);
    ctx.gpu_model_builder->AddGpuOperation(
        split_srcs, {partial_out, partial_ml}, std::move(split_op),
        "gqa_sdpa_split_kv");

    auto reduce_op = std::make_unique<FixedWorkgroupOp>(
        ::ml_drift::int3(32 * batch, num_heads, seq_len),
        ::ml_drift::int3(32, 1, 1));
    reduce_op->AddSrcTensor("partial_out", partial_out.tensor_desc);
    reduce_op->AddSrcTensor("partial_ml", partial_ml.tensor_desc);
    if (data.has_gate) {
      reduce_op->AddSrcTensor("gate", gate.tensor_desc);
    }
    reduce_op->AddDstTensor("out", out.tensor_desc);
    reduce_op->args_.AddInt("num_heads", num_heads);
    std::string reduce_decls;
    std::string reduce_reads;
    std::string reduce_accum;
    for (int u = 0; u < spt; ++u) {
      if (u == 0) {
        absl::StrAppend(&reduce_decls, "  int s0 = tid;\n");
      } else {
        absl::StrAppend(&reduce_decls, "  int s", u, " = tid + ", u * 32,
                        ";\n");
      }
    }
    for (int u = 0; u < spt; ++u) {
      absl::StrAppend(&reduce_decls, "  float4 acc", u,
                      " = ucl::Init<float4>(0.0f);\n");
      absl::StrAppend(&reduce_reads, "    float4 p", u,
                      " = ucl::Convert<float4>(args.partial_out.Read(part, "
                      "h_row, s",
                      u, "));\n");
      absl::StrAppend(&reduce_accum, "    acc", u, " = acc", u, " * alpha + p",
                      u, " * beta;\n");
    }
    std::string reduce_code = R"(
MAIN_FUNCTION($0) {
  int B = ucl::GetGroupId<0>();
  int h_q = ucl::GetGroupId<1>();
  int tid = ucl::GetLocalId<0>();
  int t_q = ucl::GetGroupId<2>();
  int h_row = t_q * args.num_heads + h_q;
  args.partial_out.SetBatchRef(B);
  args.partial_ml.SetBatchRef(B);

REDUCE_DECLS  float m_i = -1e30f;
  float l_i = 0.0f;

  for (int part = 0; part < 8; ++part) {
    float4 ml = ucl::Convert<float4>(args.partial_ml.Read(part, h_row, 0));
    float m_p = ml.x;
    float l_p = ml.y;
    if (l_p <= 0.0f) {
      continue;
    }
REDUCE_READS    float m_new = max(m_i, m_p);
    float alpha = exp(m_i - m_new);
    float beta = exp(m_p - m_new);
REDUCE_ACCUM    l_i = l_i * alpha + l_p * beta;
    m_i = m_new;
  }

  float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
OUT_EPILOGUE}
)";
    absl::StrReplaceAll({{"REDUCE_DECLS", reduce_decls},
                         {"REDUCE_READS", reduce_reads},
                         {"REDUCE_ACCUM", reduce_accum},
                         {"OUT_EPILOGUE", build_out_epilogue(spt, "t_q")}},
                        &reduce_code);
    reduce_op->code_ = std::move(reduce_code);

    std::vector<MlDriftTensorHandle> reduce_srcs = {partial_out, partial_ml};
    if (data.has_gate) {
      reduce_srcs.push_back(gate);
    }
    ctx.gpu_model_builder->AddGpuOperation(
        reduce_srcs, {out}, std::move(reduce_op), "gqa_sdpa_reduce_kv");
    RecordSdpaDecision(ctx, seq_len == 1 ? "decode_split_kv_32"
                                         : "verify_split_kv_32");
    return CheckGpuOpOk(ctx, op);
  }

  // Decode Flash-Decoding Split-KV path for `d_slices == 16` (`head_dim == 64`,
  // e.g. LFM 2.5): 16 threads per workgroup (1 slice per thread), 8 KV splits.
  if (d_slices == 16 && seq_len == 1 && kv_len >= 128) {
    constexpr int kSplitK = 8;
    const int num_blocks = ml_drift::DivideRoundUp(kv_len, 4);
    const int blocks_per_part = (num_blocks + kSplitK - 1) / kSplitK;
    LRT_TENSOR_RETURN_IF_ERROR(CheckGridProductFitsInt(
        "GqaSdpaGate", "split_kv_16 x", 16, kSplitK, batch));

    auto partial_out = ctx.gpu_model_builder->AddTensor(
        ml_drift::BHWC(batch, num_heads, kSplitK, head_dim),
        ml_drift::DataType::kFloat32);
    auto partial_ml = ctx.gpu_model_builder->AddTensor(
        ml_drift::BHWC(batch, num_heads, kSplitK, 4),
        ml_drift::DataType::kFloat32);

    auto split_op = std::make_unique<FixedWorkgroupOp>(
        ::ml_drift::int3(16 * kSplitK * batch, num_heads, 1),
        ::ml_drift::int3(16, 1, 1));
    split_op->AddSrcTensor("q", q.tensor_desc);
    split_op->AddSrcTensor("k", k.tensor_desc);
    split_op->AddSrcTensor("v", v.tensor_desc);
    if (data.has_cache) {
      split_op->AddSrcTensor("k_cache", k_cache.tensor_desc);
      split_op->AddSrcTensor("v_cache", v_cache.tensor_desc);
    }
    split_op->AddSrcTensor("mask", mask.tensor_desc);
    split_op->AddDstTensor("partial_out", partial_out.tensor_desc);
    split_op->AddDstTensor("partial_ml", partial_ml.tensor_desc);
    split_op->args_.AddInt("cache_len", cache_len);
    split_op->args_.AddInt("kv_len", kv_len);
    split_op->args_.AddInt("num_blocks", num_blocks);
    split_op->args_.AddInt("blocks_per_part", blocks_per_part);
    split_op->args_.AddInt("gqa_ratio", gqa_ratio);
    split_op->args_.AddFloat("scale", data.scale);

    std::string split_code = R"(
MAIN_FUNCTION($0) {
  int group_x = ucl::GetGroupId<0>();
  int part = group_x / args.q.Batch();
  int B = group_x % args.q.Batch();
  int h_q = ucl::GetGroupId<1>();
  int h_kv = h_q / args.gqa_ratio;
  int tid = ucl::GetLocalId<0>();
  args.q.SetBatchRef(B);
  args.k.SetBatchRef(B);
  args.v.SetBatchRef(B);
  args.mask.SetBatchRef(min(B, args.mask.Batch() - 1));
  SET_CACHE_BATCH_REF
  args.partial_out.SetBatchRef(B);
  args.partial_ml.SetBatchRef(B);

  int s0 = tid;
  float4 q0 = ucl::Convert<float4>(args.q.Read(0, h_q, s0)) * args.scale;

  float4 acc0 = ucl::Init<float4>(0.0f);
  float m_i = -1e30f;
  float l_i = 0.0f;

  __local float4 shared_dots[16];

  int b_start = part * args.blocks_per_part;
  int b_end = min(args.num_blocks, b_start + args.blocks_per_part);

  for (int b_idx = b_start; b_idx < b_end; ++b_idx) {
    int j_base = b_idx * 4;
    float4 m_vec = ucl::Convert<float4>(args.mask.Read(0, 0, b_idx));
    if (j_base + 0 >= args.kv_len) m_vec.x = -1e30f;
    if (j_base + 1 >= args.kv_len) m_vec.y = -1e30f;
    if (j_base + 2 >= args.kv_len) m_vec.z = -1e30f;
    if (j_base + 3 >= args.kv_len) m_vec.w = -1e30f;

    float block_max_mask = max(max(m_vec.x, m_vec.y), max(m_vec.z, m_vec.w));
    if (block_max_mask < -1e4f) {
      continue;
    }

    float4 my_dots = ucl::Init<float4>(0.0f);
    if (m_vec.x >= -1e4f) {
      int k_idx = j_base + 0;
      float4 k0;
      READ_K_SLICE_16
      my_dots.x = dot(q0, k0);
    }
    if (m_vec.y >= -1e4f) {
      int k_idx = j_base + 1;
      float4 k0;
      READ_K_SLICE_16
      my_dots.y = dot(q0, k0);
    }
    if (m_vec.z >= -1e4f) {
      int k_idx = j_base + 2;
      float4 k0;
      READ_K_SLICE_16
      my_dots.z = dot(q0, k0);
    }
    if (m_vec.w >= -1e4f) {
      int k_idx = j_base + 3;
      float4 k0;
      READ_K_SLICE_16
      my_dots.w = dot(q0, k0);
    }

    shared_dots[tid] = my_dots;
    ucl::SyncThreads<WorkGroup, Local>();
    if (tid < 4) {
      shared_dots[tid] += shared_dots[tid + 4] + shared_dots[tid + 8] + shared_dots[tid + 12];
    }
    ucl::SyncThreads<WorkGroup, Local>();
    float4 scores = (shared_dots[0] + shared_dots[1] + shared_dots[2] + shared_dots[3]) + m_vec;
    ucl::SyncThreads<WorkGroup, Local>();

    float block_max = max(max(scores.x, scores.y), max(scores.z, scores.w));
    float m_new = max(m_i, block_max);
    float alpha = exp(m_i - m_new);
    float px = (m_vec.x >= -1e4f) ? exp(scores.x - m_new) : 0.0f;
    float py = (m_vec.y >= -1e4f) ? exp(scores.y - m_new) : 0.0f;
    float pz = (m_vec.z >= -1e4f) ? exp(scores.z - m_new) : 0.0f;
    float pw = (m_vec.w >= -1e4f) ? exp(scores.w - m_new) : 0.0f;
    float4 p = ucl::Init<float4>(px, py, pz, pw);

    acc0 *= alpha;
    l_i = l_i * alpha + p.x + p.y + p.z + p.w;
    m_i = m_new;

    if (p.x > 0.0f) {
      int k_idx = j_base + 0;
      float4 v0;
      READ_V_SLICE_16
      acc0 += p.x * v0;
    }
    if (p.y > 0.0f) {
      int k_idx = j_base + 1;
      float4 v0;
      READ_V_SLICE_16
      acc0 += p.y * v0;
    }
    if (p.z > 0.0f) {
      int k_idx = j_base + 2;
      float4 v0;
      READ_V_SLICE_16
      acc0 += p.z * v0;
    }
    if (p.w > 0.0f) {
      int k_idx = j_base + 3;
      float4 v0;
      READ_V_SLICE_16
      acc0 += p.w * v0;
    }
  }

  { args.partial_out::type lrt_wv = ucl::Convert<args.partial_out::type>(acc0); args.partial_out.Write(lrt_wv, part, h_q, s0); }
  if (tid == 0) {
    float4 ml = ucl::Init<float4>(m_i, l_i, 0.0f, 0.0f);
    args.partial_ml.Write(ucl::Convert<args.partial_ml::type>(ml), part, h_q, 0);
  }
}
)";
    absl::StrReplaceAll({{"SET_CACHE_BATCH_REF", set_cache_batch_ref},
                         {"READ_K_SLICE_16", read_k_slice_16},
                         {"READ_V_SLICE_16", read_v_slice_16}},
                        &split_code);
    split_op->code_ = std::move(split_code);

    std::vector<MlDriftTensorHandle> split_srcs = {q, k, v};
    if (data.has_cache) {
      split_srcs.push_back(k_cache);
      split_srcs.push_back(v_cache);
    }
    split_srcs.push_back(mask);
    ctx.gpu_model_builder->AddGpuOperation(
        split_srcs, {partial_out, partial_ml}, std::move(split_op),
        "gqa_sdpa_split_kv");

    auto reduce_op = std::make_unique<FixedWorkgroupOp>(
        ::ml_drift::int3(16 * batch, num_heads, 1), ::ml_drift::int3(16, 1, 1));
    reduce_op->AddSrcTensor("partial_out", partial_out.tensor_desc);
    reduce_op->AddSrcTensor("partial_ml", partial_ml.tensor_desc);
    if (data.has_gate) {
      reduce_op->AddSrcTensor("gate", gate.tensor_desc);
    }
    reduce_op->AddDstTensor("out", out.tensor_desc);
    std::string reduce_code = R"(
MAIN_FUNCTION($0) {
  int B = ucl::GetGroupId<0>();
  int h_q = ucl::GetGroupId<1>();
  int tid = ucl::GetLocalId<0>();
  int t_q = 0;
  args.partial_out.SetBatchRef(B);
  args.partial_ml.SetBatchRef(B);

  int s0 = tid;
  float4 acc0 = ucl::Init<float4>(0.0f);
  float m_i = -1e30f;
  float l_i = 0.0f;

  for (int part = 0; part < 8; ++part) {
    float4 ml = ucl::Convert<float4>(args.partial_ml.Read(part, h_q, 0));
    float m_p = ml.x;
    float l_p = ml.y;
    if (l_p <= 0.0f) {
      continue;
    }
    float4 p0 = ucl::Convert<float4>(args.partial_out.Read(part, h_q, s0));
    float m_new = max(m_i, m_p);
    float alpha = exp(m_i - m_new);
    float beta = exp(m_p - m_new);
    acc0 = acc0 * alpha + p0 * beta;
    l_i = l_i * alpha + l_p * beta;
    m_i = m_new;
  }

  float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  float4 out0 = acc0 * inv_l;
  int out_base = h_q * 16;
  APPLY_GATE_16
  { args.out::type lrt_wv = ucl::Convert<args.out::type>(out0); args.out.Write(lrt_wv, 0, B, out_base + s0); }
}
)";
    absl::StrReplaceAll({{"APPLY_GATE_16", apply_gate_16}}, &reduce_code);
    reduce_op->code_ = std::move(reduce_code);

    std::vector<MlDriftTensorHandle> reduce_srcs = {partial_out, partial_ml};
    if (data.has_gate) {
      reduce_srcs.push_back(gate);
    }
    ctx.gpu_model_builder->AddGpuOperation(
        reduce_srcs, {out}, std::move(reduce_op), "gqa_sdpa_reduce_kv");
    RecordSdpaDecision(ctx, "decode_split_kv_16");
    return CheckGpuOpOk(ctx, op);
  }

  // Prefill: GEMM-style SDPA for long chunks (including cached Apple M5 MPP
  // chunked prefill), or tiled FlashPrefill SDPA otherwise.
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const bool used_gemm_prefill,
      TryAddGemmPrefillSdpa(ctx, data, q, k, v, k_cache, v_cache, mask, gate,
                            out, batch, seq_len, cache_len, d_slices));
  if (used_gemm_prefill ||
      TryAddFlashPrefillSdpa(ctx, data, q, k, v, k_cache, v_cache, mask, gate,
                             out, batch, seq_len, cache_len, d_slices)) {
    return CheckGpuOpOk(ctx, op);
  }

  std::vector<MlDriftTensorHandle> src_handles = {q, k, v};
  if (data.has_cache) {
    src_handles.push_back(k_cache);
    src_handles.push_back(v_cache);
  }
  src_handles.push_back(mask);
  if (data.has_gate) {
    src_handles.push_back(gate);
  }

  if (wg32_valid && (d_slices == 32 || d_slices == 64 || d_slices == 128)) {
    const int spt = d_slices / 32;
    const int num_blocks = ml_drift::DivideRoundUp(kv_len, 4);
    LRT_TENSOR_RETURN_IF_ERROR(
        CheckGridProductFitsInt("GqaSdpaGate", "fused x", 32, seq_len, batch));
    auto sdpa_op = std::make_unique<FixedWorkgroupOp>(
        ::ml_drift::int3(32 * seq_len * batch, num_heads, 1),
        ::ml_drift::int3(32, 1, 1));
    sdpa_op->AddSrcTensor("q", q.tensor_desc);
    sdpa_op->AddSrcTensor("k", k.tensor_desc);
    sdpa_op->AddSrcTensor("v", v.tensor_desc);
    if (data.has_cache) {
      sdpa_op->AddSrcTensor("k_cache", k_cache.tensor_desc);
      sdpa_op->AddSrcTensor("v_cache", v_cache.tensor_desc);
    }
    sdpa_op->AddSrcTensor("mask", mask.tensor_desc);
    if (data.has_gate) {
      sdpa_op->AddSrcTensor("gate", gate.tensor_desc);
    }
    sdpa_op->AddDstTensor("out", out.tensor_desc);
    sdpa_op->args_.AddInt("cache_len", cache_len);
    sdpa_op->args_.AddInt("kv_len", kv_len);
    sdpa_op->args_.AddInt("num_blocks", num_blocks);
    sdpa_op->args_.AddInt("gqa_ratio", gqa_ratio);
    sdpa_op->args_.AddFloat("scale", data.scale);

    std::string code = R"(
MAIN_FUNCTION($0) {
  int group_x = ucl::GetGroupId<0>();
  int t_q = group_x / args.q.Batch();
  int B = group_x % args.q.Batch();
  int h_q = ucl::GetGroupId<1>();
  int h_kv = h_q / args.gqa_ratio;
  int tid = ucl::GetLocalId<0>();
  args.q.SetBatchRef(B);
  args.k.SetBatchRef(B);
  args.v.SetBatchRef(B);
  args.mask.SetBatchRef(min(B, args.mask.Batch() - 1));
  SET_CACHE_BATCH_REF

SLICE_DECLS  float m_i = -1e30f;
  float l_i = 0.0f;

  __local float4 shared_dots[32];

  for (int b_idx = 0; b_idx < args.num_blocks; ++b_idx) {
    int j_base = b_idx * 4;
    float4 m_vec = ucl::Convert<float4>(args.mask.Read(t_q, 0, b_idx));
    if (j_base + 0 >= args.kv_len) m_vec.x = -1e30f;
    if (j_base + 1 >= args.kv_len) m_vec.y = -1e30f;
    if (j_base + 2 >= args.kv_len) m_vec.z = -1e30f;
    if (j_base + 3 >= args.kv_len) m_vec.w = -1e30f;

    float block_max_mask = max(max(m_vec.x, m_vec.y), max(m_vec.z, m_vec.w));
    if (block_max_mask < -1e4f) {
      continue;
    }

    float4 my_dots = ucl::Init<float4>(0.0f);
    if (m_vec.x >= -1e4f) {
      int k_idx = j_base + 0;
      READ_K_SLICES
      my_dots.x = DOT_EXPR;
    }
    if (m_vec.y >= -1e4f) {
      int k_idx = j_base + 1;
      READ_K_SLICES
      my_dots.y = DOT_EXPR;
    }
    if (m_vec.z >= -1e4f) {
      int k_idx = j_base + 2;
      READ_K_SLICES
      my_dots.z = DOT_EXPR;
    }
    if (m_vec.w >= -1e4f) {
      int k_idx = j_base + 3;
      READ_K_SLICES
      my_dots.w = DOT_EXPR;
    }

    shared_dots[tid] = my_dots;
    ucl::SyncThreads<WorkGroup, Local>();
    if (tid < 8) {
      shared_dots[tid] += shared_dots[tid + 8] + shared_dots[tid + 16] + shared_dots[tid + 24];
    }
    ucl::SyncThreads<WorkGroup, Local>();
    float4 scores = (shared_dots[0] + shared_dots[1] + shared_dots[2] + shared_dots[3] +
                     shared_dots[4] + shared_dots[5] + shared_dots[6] + shared_dots[7]) + m_vec;
    ucl::SyncThreads<WorkGroup, Local>();

    float block_max = max(max(scores.x, scores.y), max(scores.z, scores.w));
    float m_new = max(m_i, block_max);
    float alpha = exp(m_i - m_new);
    float px = (m_vec.x >= -1e4f) ? exp(scores.x - m_new) : 0.0f;
    float py = (m_vec.y >= -1e4f) ? exp(scores.y - m_new) : 0.0f;
    float pz = (m_vec.z >= -1e4f) ? exp(scores.z - m_new) : 0.0f;
    float pw = (m_vec.w >= -1e4f) ? exp(scores.w - m_new) : 0.0f;
    float4 p = ucl::Init<float4>(px, py, pz, pw);

ALPHA_SCALE    l_i = l_i * alpha + p.x + p.y + p.z + p.w;
    m_i = m_new;

    if (p.x > 0.0f) {
      int k_idx = j_base + 0;
      READ_V_SLICES
V_ACCUM_X
    }
    if (p.y > 0.0f) {
      int k_idx = j_base + 1;
      READ_V_SLICES
V_ACCUM_Y
    }
    if (p.z > 0.0f) {
      int k_idx = j_base + 2;
      READ_V_SLICES
V_ACCUM_Z
    }
    if (p.w > 0.0f) {
      int k_idx = j_base + 3;
      READ_V_SLICES
V_ACCUM_W
    }
  }

  float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
OUT_EPILOGUE}
)";
    absl::StrReplaceAll(
        {{"SET_CACHE_BATCH_REF", set_cache_batch_ref},
         {"SLICE_DECLS", build_slice_decls(spt, "t_q")},
         {"READ_K_SLICES", build_read_slices("k", "k_cache", "k", spt)},
         {"DOT_EXPR", build_dot_expr(spt)},
         {"ALPHA_SCALE", build_alpha_scale(spt)},
         {"READ_V_SLICES", build_read_slices("v", "v_cache", "v", spt)},
         {"V_ACCUM_X", build_v_accum(spt, "p.x")},
         {"V_ACCUM_Y", build_v_accum(spt, "p.y")},
         {"V_ACCUM_Z", build_v_accum(spt, "p.z")},
         {"V_ACCUM_W", build_v_accum(spt, "p.w")},
         {"OUT_EPILOGUE", build_out_epilogue(spt, "t_q")}},
        &code);
    sdpa_op->code_ = std::move(code);

    ctx.gpu_model_builder->AddGpuOperation(
        src_handles, {out}, std::move(sdpa_op), "gqa_sdpa_gate_fused");
    RecordSdpaDecision(ctx, seq_len == 1 ? "decode_fused_32"
                                         : "prefill_fused_32");
  } else if (d_slices == 16) {
    const int num_blocks = ml_drift::DivideRoundUp(kv_len, 4);
    LRT_TENSOR_RETURN_IF_ERROR(CheckGridProductFitsInt(
        "GqaSdpaGate", "fused_16 x", 16, seq_len, batch));
    auto sdpa_op = std::make_unique<FixedWorkgroupOp>(
        ::ml_drift::int3(16 * seq_len * batch, num_heads, 1),
        ::ml_drift::int3(16, 1, 1));
    sdpa_op->AddSrcTensor("q", q.tensor_desc);
    sdpa_op->AddSrcTensor("k", k.tensor_desc);
    sdpa_op->AddSrcTensor("v", v.tensor_desc);
    if (data.has_cache) {
      sdpa_op->AddSrcTensor("k_cache", k_cache.tensor_desc);
      sdpa_op->AddSrcTensor("v_cache", v_cache.tensor_desc);
    }
    sdpa_op->AddSrcTensor("mask", mask.tensor_desc);
    if (data.has_gate) {
      sdpa_op->AddSrcTensor("gate", gate.tensor_desc);
    }
    sdpa_op->AddDstTensor("out", out.tensor_desc);
    sdpa_op->args_.AddInt("cache_len", cache_len);
    sdpa_op->args_.AddInt("kv_len", kv_len);
    sdpa_op->args_.AddInt("num_blocks", num_blocks);
    sdpa_op->args_.AddInt("gqa_ratio", gqa_ratio);
    sdpa_op->args_.AddFloat("scale", data.scale);

    std::string code = R"(
MAIN_FUNCTION($0) {
  int group_x = ucl::GetGroupId<0>();
  int t_q = group_x / args.q.Batch();
  int B = group_x % args.q.Batch();
  int h_q = ucl::GetGroupId<1>();
  int h_kv = h_q / args.gqa_ratio;
  int tid = ucl::GetLocalId<0>();
  args.q.SetBatchRef(B);
  args.k.SetBatchRef(B);
  args.v.SetBatchRef(B);
  args.mask.SetBatchRef(min(B, args.mask.Batch() - 1));
  SET_CACHE_BATCH_REF

  int s0 = tid;
  float4 q0 = ucl::Convert<float4>(args.q.Read(t_q, h_q, s0)) * args.scale;

  float4 acc0 = ucl::Init<float4>(0.0f);
  float m_i = -1e30f;
  float l_i = 0.0f;

  __local float4 shared_dots[16];

  for (int b_idx = 0; b_idx < args.num_blocks; ++b_idx) {
    int j_base = b_idx * 4;
    float4 m_vec = ucl::Convert<float4>(args.mask.Read(t_q, 0, b_idx));
    if (j_base + 0 >= args.kv_len) m_vec.x = -1e30f;
    if (j_base + 1 >= args.kv_len) m_vec.y = -1e30f;
    if (j_base + 2 >= args.kv_len) m_vec.z = -1e30f;
    if (j_base + 3 >= args.kv_len) m_vec.w = -1e30f;

    float block_max_mask = max(max(m_vec.x, m_vec.y), max(m_vec.z, m_vec.w));
    if (block_max_mask < -1e4f) {
      continue;
    }

    float4 my_dots = ucl::Init<float4>(0.0f);
    if (m_vec.x >= -1e4f) {
      int k_idx = j_base + 0;
      float4 k0;
      READ_K_SLICE_16
      my_dots.x = dot(q0, k0);
    }
    if (m_vec.y >= -1e4f) {
      int k_idx = j_base + 1;
      float4 k0;
      READ_K_SLICE_16
      my_dots.y = dot(q0, k0);
    }
    if (m_vec.z >= -1e4f) {
      int k_idx = j_base + 2;
      float4 k0;
      READ_K_SLICE_16
      my_dots.z = dot(q0, k0);
    }
    if (m_vec.w >= -1e4f) {
      int k_idx = j_base + 3;
      float4 k0;
      READ_K_SLICE_16
      my_dots.w = dot(q0, k0);
    }

    shared_dots[tid] = my_dots;
    ucl::SyncThreads<WorkGroup, Local>();
    if (tid < 4) {
      shared_dots[tid] += shared_dots[tid + 4] + shared_dots[tid + 8] + shared_dots[tid + 12];
    }
    ucl::SyncThreads<WorkGroup, Local>();
    float4 scores = (shared_dots[0] + shared_dots[1] + shared_dots[2] + shared_dots[3]) + m_vec;
    ucl::SyncThreads<WorkGroup, Local>();

    float block_max = max(max(scores.x, scores.y), max(scores.z, scores.w));
    float m_new = max(m_i, block_max);
    float alpha = exp(m_i - m_new);
    float px = (m_vec.x >= -1e4f) ? exp(scores.x - m_new) : 0.0f;
    float py = (m_vec.y >= -1e4f) ? exp(scores.y - m_new) : 0.0f;
    float pz = (m_vec.z >= -1e4f) ? exp(scores.z - m_new) : 0.0f;
    float pw = (m_vec.w >= -1e4f) ? exp(scores.w - m_new) : 0.0f;
    float4 p = ucl::Init<float4>(px, py, pz, pw);

    acc0 *= alpha;
    l_i = l_i * alpha + p.x + p.y + p.z + p.w;
    m_i = m_new;

    if (p.x > 0.0f) {
      int k_idx = j_base + 0;
      float4 v0;
      READ_V_SLICE_16
      acc0 += p.x * v0;
    }
    if (p.y > 0.0f) {
      int k_idx = j_base + 1;
      float4 v0;
      READ_V_SLICE_16
      acc0 += p.y * v0;
    }
    if (p.z > 0.0f) {
      int k_idx = j_base + 2;
      float4 v0;
      READ_V_SLICE_16
      acc0 += p.z * v0;
    }
    if (p.w > 0.0f) {
      int k_idx = j_base + 3;
      float4 v0;
      READ_V_SLICE_16
      acc0 += p.w * v0;
    }
  }

  float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  float4 out0 = acc0 * inv_l;
  int out_base = h_q * 16;
  APPLY_GATE_16
  { args.out::type lrt_wv = ucl::Convert<args.out::type>(out0); args.out.Write(lrt_wv, t_q, B, out_base + s0); }
}
)";
    absl::StrReplaceAll({{"SET_CACHE_BATCH_REF", set_cache_batch_ref},
                         {"READ_K_SLICE_16", read_k_slice_16},
                         {"READ_V_SLICE_16", read_v_slice_16},
                         {"APPLY_GATE_16", apply_gate_16}},
                        &code);
    sdpa_op->code_ = std::move(code);

    ctx.gpu_model_builder->AddGpuOperation(
        src_handles, {out}, std::move(sdpa_op), "gqa_sdpa_gate_fused");
    RecordSdpaDecision(ctx, seq_len == 1 ? "decode_fused_16"
                                         : "prefill_fused_16");
  } else {
    LRT_TENSOR_RETURN_IF_ERROR(
        CheckGridProductFitsInt("GqaSdpaGate", "generic x", seq_len, batch));
    auto sdpa_op = std::make_unique<FixedWorkgroupOp>(
        ::ml_drift::int3(seq_len * batch, num_heads, 1),
        ::ml_drift::int3(1, 1, 1));
    sdpa_op->AddSrcTensor("q", q.tensor_desc);
    sdpa_op->AddSrcTensor("k", k.tensor_desc);
    sdpa_op->AddSrcTensor("v", v.tensor_desc);
    if (data.has_cache) {
      sdpa_op->AddSrcTensor("k_cache", k_cache.tensor_desc);
      sdpa_op->AddSrcTensor("v_cache", v_cache.tensor_desc);
    }
    sdpa_op->AddSrcTensor("mask", mask.tensor_desc);
    if (data.has_gate) {
      sdpa_op->AddSrcTensor("gate", gate.tensor_desc);
    }
    sdpa_op->AddDstTensor("out", out.tensor_desc);
    sdpa_op->args_.AddInt("cache_len", cache_len);
    sdpa_op->args_.AddInt("kv_len", kv_len);
    sdpa_op->args_.AddInt("gqa_ratio", gqa_ratio);
    sdpa_op->args_.AddFloat("scale", data.scale);

    const std::string read_k_single =
        data.has_cache
            ? R"(k_val = (j < args.cache_len)
                  ? ucl::Convert<float4>(args.k_cache.Read(j, h_kv, s))
                  : ucl::Convert<float4>(args.k.Read(j - args.cache_len, h_kv, s));)"
            : R"(k_val = ucl::Convert<float4>(args.k.Read(j, h_kv, s));)";
    const std::string read_v_single =
        data.has_cache
            ? R"(v_val = (j < args.cache_len)
                  ? ucl::Convert<float4>(args.v_cache.Read(j, h_kv, s))
                  : ucl::Convert<float4>(args.v.Read(j - args.cache_len, h_kv, s));)"
            : R"(v_val = ucl::Convert<float4>(args.v.Read(j, h_kv, s));)";
    const std::string apply_gate_single =
        data.has_gate
            ? R"(float4 g_val = ucl::Convert<float4>(args.gate.Read(t_q, B, out_base + s));
    out_val = out_val / (ucl::Init<float4>(1.0f) + exp(-g_val));)"
            : "";

    // One pass of online softmax over the keys: the running max `m_i`, the
    // normalizer `l_i` and the unnormalized outputs `acc` of every slice are
    // rescaled whenever the max grows, so each score is computed once.
    std::string code = R"(
MAIN_FUNCTION($0) {
  int linear_xb = ucl::GetGlobalId<0>();
  int t_q = linear_xb / args.q.Batch();
  int B = linear_xb % args.q.Batch();
  int h_q = ucl::GetGlobalId<1>();
  if (t_q >= args.q.Width() || h_q >= args.q.Height()) {
    return;
  }
  int h_kv = h_q / args.gqa_ratio;
  args.q.SetBatchRef(B);
  args.k.SetBatchRef(B);
  args.v.SetBatchRef(B);
  args.mask.SetBatchRef(min(B, args.mask.Batch() - 1));
  SET_CACHE_BATCH_REF

  float m_i = -1e30f;
  float l_i = 0.0f;
  float4 acc[D_SLICES];
  for (int s = 0; s < D_SLICES; ++s) {
    acc[s] = ucl::Init<float4>(0.0f);
  }
  for (int j = 0; j < args.kv_len; ++j) {
    float4 m_vec = ucl::Convert<float4>(args.mask.Read(t_q, 0, j / 4));
    int comp = j % 4;
    float m_val = m_vec.w;
    if (comp == 0) {
      m_val = m_vec.x;
    } else if (comp == 1) {
      m_val = m_vec.y;
    } else if (comp == 2) {
      m_val = m_vec.z;
    }
    if (m_val < -1e4f) {
      continue;
    }
    float dot_acc = 0.0f;
    for (int s = 0; s < D_SLICES; ++s) {
      float4 q_val = ucl::Convert<float4>(args.q.Read(t_q, h_q, s));
      float4 k_val;
      READ_K_SINGLE
      dot_acc += dot(q_val, k_val);
    }
    float score = dot_acc * args.scale + m_val;
    float m_new = max(m_i, score);
    float correction = exp(m_i - m_new);
    float p = exp(score - m_new);
    l_i = l_i * correction + p;
    for (int s = 0; s < D_SLICES; ++s) {
      float4 v_val;
      READ_V_SINGLE
      acc[s] = acc[s] * correction + p * v_val;
    }
    m_i = m_new;
  }

  float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  int out_base = h_q * D_SLICES;
  for (int s = 0; s < D_SLICES; ++s) {
    float4 out_val = acc[s] * inv_l;
    APPLY_GATE_SINGLE
    { args.out::type lrt_wv = ucl::Convert<args.out::type>(out_val); args.out.Write(lrt_wv, t_q, B, out_base + s); }
  }
}
)";
    absl::StrReplaceAll({{"SET_CACHE_BATCH_REF", set_cache_batch_ref},
                         {"READ_K_SINGLE", read_k_single},
                         {"READ_V_SINGLE", read_v_single},
                         {"APPLY_GATE_SINGLE", apply_gate_single},
                         {"D_SLICES", std::to_string(d_slices)}},
                        &code);
    sdpa_op->code_ = std::move(code);

    ctx.gpu_model_builder->AddGpuOperation(
        src_handles, {out}, std::move(sdpa_op), "gqa_sdpa_gate_fused");
    RecordSdpaDecision(ctx, seq_len == 1 ? "decode_generic"
                                         : "prefill_generic");
  }

  return CheckGpuOpOk(ctx, op);
}

// ============================================================================
// 4. CausalConv1dSiLUOperation
// ============================================================================

absl::Status OpMixin<CausalConv1dSiLUOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  if (op.inputs.size() != 3) {
    return absl::InvalidArgumentError(absl::StrCat(
        "CausalConv1dSiLU expects 3 inputs, got ", op.inputs.size()));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(const CausalConv1dSiLUOperation& data,
                              op.As<CausalConv1dSiLUOperation>());
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.size() != 2) {
    return absl::InvalidArgumentError(absl::StrCat(
        "CausalConv1dSiLU expects 2 outputs, got ", outputs.size()));
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(auto mixed_qkv,
                              GetTensorHandle(ctx, op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto conv_state_in,
                              GetTensorHandle(ctx, op.inputs[1]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto conv_filter,
                              GetTensorHandle(ctx, op.inputs[2]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto qkv_out, GetTensorHandle(ctx, outputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto conv_state_out,
                              GetTensorHandle(ctx, outputs[1]));

  const int kernel_size = data.kernel_size;
  const int state_len = kernel_size - 1;
  const int seq_len = mixed_qkv.tensor_desc.GetBHWCShape().w;

  // Single fused kernel: causal depthwise conv1d + SiLU activation + rolling
  // conv_state_out update.
  ml_drift::GPUOperation conv_op;
  conv_op.AddSrcTensor("mixed_qkv", mixed_qkv.tensor_desc);
  conv_op.AddSrcTensor("conv_state_in", conv_state_in.tensor_desc);
  conv_op.AddSrcTensor("conv_filter", conv_filter.tensor_desc);
  conv_op.AddDstTensor("qkv_out", qkv_out.tensor_desc);
  conv_op.AddDstTensor("conv_state_out", conv_state_out.tensor_desc);
  conv_op.args_.AddInt("kernel_size", kernel_size);
  conv_op.args_.AddInt("state_len", state_len);
  conv_op.args_.AddInt("seq_len", seq_len);
  conv_op.tensor_to_grid_ = ml_drift::TensorToGrid::kWBToX_HDToY_SToZ;
  conv_op.code_ = R"(
MAIN_FUNCTION($0) {
  int linear_xb = ucl::GetGlobalId<0>();
  int X = linear_xb / args.qkv_out.Batch();
  int B = linear_xb % args.qkv_out.Batch();
  int Y = ucl::GetGlobalId<1>();
  int S = ucl::GetGlobalId<2>();
  if (X >= args.qkv_out.Width() || Y >= args.qkv_out.Height() || S >= args.qkv_out.Slices()) {
    return;
  }
  args.mixed_qkv.SetBatchRef(B);
  args.conv_state_in.SetBatchRef(B);
  args.qkv_out.SetBatchRef(B);
  args.conv_state_out.SetBatchRef(B);

  float4 acc = ucl::Init<float4>(0.0f);
  for (int tap = 0; tap < args.kernel_size; ++tap) {
    int pos = X - args.state_len + tap;
    float4 val;
    if (pos < 0) {
      val = ucl::Convert<float4>(args.conv_state_in.Read(pos + args.state_len, Y, S));
    } else {
      val = ucl::Convert<float4>(args.mixed_qkv.Read(pos, Y, S));
    }
    float4 w = ucl::Convert<float4>(args.conv_filter.Read(tap, 0, S));
    acc += val * w;
  }
  float4 res = acc / (ucl::Init<float4>(1.0f) + exp(-acc));
  { args.qkv_out::type lrt_wv = ucl::Convert<args.qkv_out::type>(res); args.qkv_out.Write(lrt_wv, X, Y, S); }

  if (args.seq_len >= args.state_len) {
    if (X < args.state_len) {
      int pos = args.seq_len - args.state_len + X;
      args.conv_state_out.Write(args.mixed_qkv.Read(pos, Y, S), X, Y, S);
    }
  } else if (X == 0) {
    for (int sx = 0; sx < args.state_len; ++sx) {
      int pos = args.seq_len - args.state_len + sx;
      args.conv_state_out::type sval;
      if (pos < 0) {
        sval = args.conv_state_in.Read(pos + args.state_len, Y, S);
      } else {
        sval = args.mixed_qkv.Read(pos, Y, S);
      }
      args.conv_state_out.Write(sval, sx, Y, S);
    }
  }
}
)";
  ctx.gpu_model_builder->AddGpuOperation(
      {mixed_qkv, conv_state_in, conv_filter}, {qkv_out, conv_state_out},
      std::make_unique<ml_drift::GPUOperation>(std::move(conv_op)),
      "causal_conv1d_silu_fused");

  return CheckGpuOpOk(ctx, op);
}

// ============================================================================
// 5. SparseMoeGatedMlpOperation
// ============================================================================

namespace {

enum class MoeWeightMode {
  kFloat = 0,
  kInt8PerChannel = 1,
  kInt4Block32 = 2,
  kInt8Block32 = 3,
};

// Releases the materialized host bytes of a MoE weight buffer and of its lazy
// blockwise quantization parameters (either may be null) when the upload
// scope ends, including on early error returns.
class MoeHostDataReleaser {
 public:
  explicit MoeHostDataReleaser(Buffer* buf,
                               BlockwiseQuantization* bwq = nullptr)
      : buf_(buf), bwq_(bwq) {}
  MoeHostDataReleaser(const MoeHostDataReleaser&) = delete;
  MoeHostDataReleaser& operator=(const MoeHostDataReleaser&) = delete;
  ~MoeHostDataReleaser() {
    if (buf_ != nullptr) buf_->ReleaseMaterializedData();
    if (bwq_ != nullptr) bwq_->ReleaseMaterializedData();
  }

 private:
  Buffer* buf_;
  BlockwiseQuantization* bwq_;
};

// Returns the shader expression `idx_expr / scale_div` of a scale block
// index, shifting when `scale_div` is 1, 2, 4, or 8.
std::string ScaleBlockIndexExpr(absl::string_view idx_expr, int scale_div) {
  switch (scale_div) {
    case 1:
      return std::string(idx_expr);
    case 2:
      return absl::StrCat("(", idx_expr, " >> 1)");
    case 4:
      return absl::StrCat("(", idx_expr, " >> 2)");
    case 8:
      return absl::StrCat("(", idx_expr, " >> 3)");
    default:
      return absl::StrCat("(", idx_expr, " / ", scale_div, ")");
  }
}

struct MoeConstantWeightHandles {
  MoeWeightMode mode = MoeWeightMode::kFloat;
  int scale_blocks_per_group = 1;  // block_size / 32 (1=b32, 2=b64, 4=b128)
  MlDriftTensorHandle weight_handle;
  std::optional<MlDriftTensorHandle> scale_handle;
  std::optional<MlDriftTensorHandle> zero_point_handle;
};

absl::StatusOr<MlDriftTensorHandle> AddOrReuseConstBufferDescriptor(
    MlDriftBuildContext& ctx, absl::string_view cache_key,
    ml_drift::TensorDescriptor desc) {
  if (!cache_key.empty()) {
    auto it = ctx.weight_name_to_handle.find(cache_key);
    if (it != ctx.weight_name_to_handle.end()) {
      return it->second;
    }
    if (ctx.shared_weight_descriptors != nullptr) {
      auto shared_it = ctx.shared_weight_descriptors->find(cache_key);
      if (shared_it != ctx.shared_weight_descriptors->end()) {
        MlDriftTensorHandle handle = ctx.gpu_model_builder->AddConstantTensor(
            CopyDescriptorWithoutData(shared_it->second));
        ctx.weight_name_to_handle.insert({std::string(cache_key), handle});
        return handle;
      }
      if (ctx.upload_or_store_shared_weight != nullptr) {
        LRT_TENSOR_ASSIGN_OR_RETURN(
            MlDriftTensorHandle handle,
            ctx.upload_or_store_shared_weight(std::string(cache_key),
                                              std::move(desc)));
        ctx.weight_name_to_handle.insert({std::string(cache_key), handle});
        return handle;
      }
      auto [ins_it, _] = ctx.shared_weight_descriptors->try_emplace(
          cache_key, std::move(desc));
      MlDriftTensorHandle handle = ctx.gpu_model_builder->AddConstantTensor(
          CopyDescriptorWithoutData(ins_it->second));
      ctx.weight_name_to_handle.insert({std::string(cache_key), handle});
      return handle;
    }
  }
  MlDriftTensorHandle handle =
      ctx.gpu_model_builder->AddConstantTensor(std::move(desc));
  if (!cache_key.empty()) {
    ctx.weight_name_to_handle.insert({std::string(cache_key), handle});
  }
  return handle;
}

std::optional<MoeConstantWeightHandles> TryReuseCachedMoeHandles(
    MlDriftBuildContext& ctx, MoeWeightMode mode, absl::string_view w_key,
    absl::string_view s_key, absl::string_view zp_key, bool require_zp,
    int scale_blocks_per_group = 1) {
  if (w_key.empty() || s_key.empty()) return std::nullopt;
  auto has_key = [&](absl::string_view key) -> bool {
    if (ctx.weight_name_to_handle.contains(key)) return true;
    return ctx.shared_weight_descriptors != nullptr &&
           ctx.shared_weight_descriptors->contains(key);
  };
  if (!has_key(w_key) || !has_key(s_key) ||
      (require_zp && (zp_key.empty() || !has_key(zp_key)))) {
    return std::nullopt;
  }
  auto lookup_or_add = [&](absl::string_view key) -> MlDriftTensorHandle {
    auto it = ctx.weight_name_to_handle.find(key);
    if (it != ctx.weight_name_to_handle.end()) {
      return it->second;
    }
    auto shared_it = ctx.shared_weight_descriptors->find(key);
    MlDriftTensorHandle handle = ctx.gpu_model_builder->AddConstantTensor(
        CopyDescriptorWithoutData(shared_it->second));
    ctx.weight_name_to_handle.insert({std::string(key), handle});
    return handle;
  };
  MlDriftTensorHandle w_handle = lookup_or_add(w_key);
  MlDriftTensorHandle s_handle = lookup_or_add(s_key);
  std::optional<MlDriftTensorHandle> zp_handle;
  if (!zp_key.empty() && has_key(zp_key)) {
    zp_handle = lookup_or_add(zp_key);
  }
  return MoeConstantWeightHandles{
      .mode = mode,
      .scale_blocks_per_group = scale_blocks_per_group,
      .weight_handle = w_handle,
      .scale_handle = s_handle,
      .zero_point_handle = zp_handle,
  };
}

absl::StatusOr<MoeConstantWeightHandles> UploadMoeMatrixWeight(
    MlDriftBuildContext& ctx, const graph::Tensor& weight_tensor,
    int expected_rows, int expected_cols, ml_drift::DataType float_type) {
  LRT_TENSOR_ASSIGN_OR_RETURN(const graph::TensorInformation& info,
                              graph::GetInfo(weight_tensor));
  int64_t flat_rows = 0;
  int cols = 0;
  if (info.shape.size() == 2) {
    if (info.shape[0] <= 0 || info.shape[1] <= 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "MoE weight '", info.name,
          "' must have positive dimensions, got shape ", ShapeStr(info.shape)));
    }
    flat_rows = info.shape[0];
    cols = info.shape[1];
  } else if (info.shape.size() == 3) {
    if (info.shape[0] <= 0 || info.shape[1] <= 0 || info.shape[2] <= 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "MoE weight '", info.name,
          "' must have positive dimensions, got shape ", ShapeStr(info.shape)));
    }
    flat_rows = int64_t{info.shape[0]} * info.shape[1];
    cols = info.shape[2];
  } else {
    return absl::InvalidArgumentError(
        absl::StrCat("MoE weight '", info.name,
                     "' must be 2D or 3D, got shape ", ShapeStr(info.shape)));
  }
  if (expected_rows <= 0 || expected_cols <= 0 || flat_rows != expected_rows ||
      cols != expected_cols || cols % 4 != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "MoE weight '", info.name, "' has flattened shape [", flat_rows, ", ",
        cols, "], expected [", expected_rows, ", ", expected_cols,
        "] with rows > 0, cols > 0, and cols % 4 == 0"));
  }
  const int rows = expected_rows;

  const uint64_t total_elems_u64 = uint64_t{static_cast<uint32_t>(rows)} *
                                   uint64_t{static_cast<uint32_t>(cols)};
  // Whether `n` fits both a 32-bit `BHWC` channel count and `size_t`.
  const auto fits_int = [](uint64_t n) {
    return n <= static_cast<uint64_t>(std::numeric_limits<int>::max()) &&
           n <= static_cast<uint64_t>(std::numeric_limits<size_t>::max());
  };
  const auto fits_size_t = [](uint64_t n) {
    return n <= static_cast<uint64_t>(std::numeric_limits<size_t>::max());
  };
  const auto too_large = [&](absl::string_view what) {
    return absl::InvalidArgumentError(
        absl::StrCat("MoE weight '", info.name, "' of shape [", rows, ", ",
                     cols, "] is too large for its ", what));
  };
  // Cached GPU constants are only reused for weights of the same shape.
  const std::string shape_key = absl::StrCat(":", rows, "x", cols);
  if (info.type == Type::kI4) {
    if (info.quantization == nullptr) {
      return absl::InvalidArgumentError(
          absl::StrCat("MoE I4 weight '", info.name, "' missing quantization"));
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(BlockwiseQuantization& bq,
                                info.quantization->As<BlockwiseQuantization>());
    const int block_size = bq.block_size;
    if (bq.quantized_dimension != 0 ||
        (block_size != 32 && block_size != 64 && block_size != 128 &&
         block_size != 256) ||
        cols % block_size != 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("MoE I4 weight '", info.name,
                       "' requires quantized_dimension=0, block_size in "
                       "{32, 64, 128, 256}, and cols % block_size == 0"));
    }
    const std::string scale_tag =
        block_size == 32 ? "" : absl::StrCat("b", block_size);
    const std::string w_key =
        info.name.empty() ? ""
                          : absl::StrCat(info.name, ":moe_q4_w", shape_key);
    const std::string s_key =
        info.name.empty()
            ? ""
            : absl::StrCat(info.name, ":moe_q4", scale_tag,
                           "_s:", static_cast<int>(float_type), shape_key);
    // Always construct `zp_key` when named (lazy asymmetric weights report
    // `IsSymmetric()` as true before `EnsureMaterialized()`); probe for a
    // cached ZP tensor on hit and require it if host data is present and ZPs
    // are known/possible. Bufferless warm-cache/Pass-2 stubs rely on whatever
    // `:moe_q4*_zp:` Pass 1 / the persistent weight cache actually stored.
    const std::string zp_key =
        info.name.empty()
            ? ""
            : absl::StrCat(info.name, ":moe_q4", scale_tag,
                           "_zp:", static_cast<int>(float_type), shape_key);
    const bool require_zp =
        info.buffer != nullptr &&
        (!bq.zero_points.IsSymmetric() ||
         (!bq.IsMaterialized() &&
          (bq.MayHaveFloatZeroPoints() || bq.HasIntegerZeroPoints())));
    if (auto cached = TryReuseCachedMoeHandles(
            ctx, MoeWeightMode::kInt4Block32, w_key, s_key, zp_key, require_zp,
            block_size / 32);
        cached.has_value()) {
      return *cached;
    }
    if (info.buffer == nullptr) {
      return absl::InvalidArgumentError(absl::StrCat(
          "MoE weight '", info.name, "' must be a constant tensor"));
    }
    const MoeHostDataReleaser host_releaser(info.buffer.get(), &bq);
    const uint64_t total_chunks32_u64 = total_elems_u64 / 32;
    const uint64_t total_scale_blocks_u64 =
        total_elems_u64 / static_cast<uint64_t>(block_size);
    const uint64_t weight_bytes_u64 = total_chunks32_u64 * 16;
    if (!fits_int(total_chunks32_u64 * 4) || !fits_size_t(weight_bytes_u64)) {
      return too_large("I4 blocks");
    }
    const size_t total_scale_blocks =
        static_cast<size_t>(total_scale_blocks_u64);
    const size_t weight_bytes = static_cast<size_t>(weight_bytes_u64);
    bq.EnsureMaterialized();
    if (rows % 4 != 0 || bq.scales.size() != total_scale_blocks) {
      return absl::InvalidArgumentError(
          absl::StrCat("MoE I4 weight '", info.name, "' has ", bq.scales.size(),
                       " scales (rows=", rows, ", block_size=", block_size,
                       "), expected ", total_scale_blocks,
                       " with rows % 4 == 0"));
    }
    LRT_TENSOR_RETURN_IF_ERROR(
        bq.zero_points.Validate<float>(total_scale_blocks));

    ml_drift::TensorDescriptor w_desc(ml_drift::DataType::kInt32,
                                      ml_drift::TensorStorageType::kBuffer,
                                      ml_drift::Layout::kLinear);
    w_desc.SetBHWCShape(
        ml_drift::BHWC(1, 1, 1, static_cast<int>(total_chunks32_u64 * 4)));
    {
      LockedBufferSpan<const std::byte> locked = info.buffer->Lock();
      if (locked.size() != weight_bytes) {
        return absl::InvalidArgumentError(absl::StrCat(
            "MoE I4 weight '", info.name, "' byte size mismatch: got ",
            locked.size(), ", expected ", weight_bytes));
      }
      PrefaultPagesInParallel(locked.data(), locked.size());
      w_desc.UploadDataRaw(absl::MakeConstSpan(locked.data(), locked.size()));
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(
        MlDriftTensorHandle w_handle,
        AddOrReuseConstBufferDescriptor(ctx, w_key, std::move(w_desc)));

    // Scales (and zero points) stay row-major, `(row, block)` at
    // `row * (cols / block_size) + block`, indexed by `chunk32 / (block_size /
    // 32)` in the decode and token-grouped kernels.
    ml_drift::TensorDescriptor s_desc(float_type,
                                      ml_drift::TensorStorageType::kBuffer,
                                      ml_drift::Layout::kLinear);
    s_desc.SetBHWCShape(
        ml_drift::BHWC(1, 1, 1, static_cast<int>(total_scale_blocks_u64)));
    s_desc.UploadData(bq.scales.data());
    LRT_TENSOR_ASSIGN_OR_RETURN(
        MlDriftTensorHandle s_handle,
        AddOrReuseConstBufferDescriptor(ctx, s_key, std::move(s_desc)));
    std::optional<MlDriftTensorHandle> zp_handle;
    if (!bq.zero_points.IsSymmetric()) {
      ml_drift::TensorDescriptor zp_desc(float_type,
                                         ml_drift::TensorStorageType::kBuffer,
                                         ml_drift::Layout::kLinear);
      zp_desc.SetBHWCShape(
          ml_drift::BHWC(1, 1, 1, static_cast<int>(total_scale_blocks_u64)));
      std::vector<float> zps(total_scale_blocks, 0.0f);
      LRT_TENSOR_RETURN_IF_ERROR(
          bq.zero_points.Visit(bq.scales.size(), [&](auto zp_view) {
            for (size_t i = 0; i < total_scale_blocks; ++i) {
              zps[i] = static_cast<float>(zp_view[i]);
            }
          }));
      zp_desc.UploadData(zps.data());
      LRT_TENSOR_ASSIGN_OR_RETURN(
          zp_handle,
          AddOrReuseConstBufferDescriptor(ctx, zp_key, std::move(zp_desc)));
    }
    return MoeConstantWeightHandles{
        .mode = MoeWeightMode::kInt4Block32,
        .scale_blocks_per_group = block_size / 32,
        .weight_handle = w_handle,
        .scale_handle = s_handle,
        .zero_point_handle = zp_handle,
    };
  }

  if (info.type == Type::kI8) {
    if (info.quantization == nullptr) {
      return absl::InvalidArgumentError(
          absl::StrCat("MoE I8 weight '", info.name, "' missing quantization"));
    }
    if (absl::StatusOr<BlockwiseQuantization&> bq =
            info.quantization->As<BlockwiseQuantization>();
        bq.ok() && bq->quantized_dimension == 0 && bq->block_size == 32 &&
        cols % 32 == 0 && rows % 4 == 0) {
      const std::string w_key =
          info.name.empty()
              ? ""
              : absl::StrCat(info.name, ":moe_q8b32_w", shape_key);
      const std::string s_key =
          info.name.empty()
              ? ""
              : absl::StrCat(info.name,
                             ":moe_q8b32_s:", static_cast<int>(float_type),
                             shape_key);
      const std::string zp_key =
          info.name.empty()
              ? ""
              : absl::StrCat(info.name,
                             ":moe_q8b32_zp:", static_cast<int>(float_type),
                             shape_key);
      const bool require_zp =
          info.buffer != nullptr &&
          (!bq->zero_points.IsSymmetric() ||
           (!bq->IsMaterialized() &&
            (bq->MayHaveFloatZeroPoints() || bq->HasIntegerZeroPoints())));
      if (auto cached = TryReuseCachedMoeHandles(
              ctx, MoeWeightMode::kInt8Block32, w_key, s_key, zp_key,
              require_zp);
          cached.has_value()) {
        return *cached;
      }
      if (info.buffer == nullptr) {
        return absl::InvalidArgumentError(absl::StrCat(
            "MoE weight '", info.name, "' must be a constant tensor"));
      }
      const MoeHostDataReleaser host_releaser(info.buffer.get(), &*bq);
      const uint64_t total_blocks_u64 = total_elems_u64 / 32;
      if (!fits_int(total_blocks_u64 * 8) || !fits_size_t(total_elems_u64)) {
        return too_large("I8 blocks");
      }
      const size_t total_blocks = static_cast<size_t>(total_blocks_u64);
      const size_t total_elems = static_cast<size_t>(total_elems_u64);
      bq->EnsureMaterialized();
      if (bq->scales.size() != total_blocks) {
        return absl::InvalidArgumentError(absl::StrCat(
            "MoE blockwise I8 weight '", info.name, "' has ", bq->scales.size(),
            " scales, expected ", total_blocks));
      }
      LRT_TENSOR_RETURN_IF_ERROR(bq->zero_points.Validate<float>(total_blocks));

      ml_drift::TensorDescriptor w_desc(ml_drift::DataType::kInt32,
                                        ml_drift::TensorStorageType::kBuffer,
                                        ml_drift::Layout::kLinear);
      w_desc.SetBHWCShape(
          ml_drift::BHWC(1, 1, 1, static_cast<int>(total_blocks_u64 * 8)));
      {
        LockedBufferSpan<const std::byte> locked = info.buffer->Lock();
        if (locked.size() != total_elems) {
          return absl::InvalidArgumentError(
              absl::StrCat("MoE blockwise I8 weight '", info.name,
                           "' byte size mismatch: got ", locked.size(),
                           ", expected ", total_elems));
        }
        PrefaultPagesInParallel(locked.data(), locked.size());
        w_desc.UploadDataRaw(absl::MakeConstSpan(locked.data(), locked.size()));
      }
      LRT_TENSOR_ASSIGN_OR_RETURN(
          MlDriftTensorHandle w_handle,
          AddOrReuseConstBufferDescriptor(ctx, w_key, std::move(w_desc)));

      // Row-major scales / zero points, as for `kInt4Block32`.
      ml_drift::TensorDescriptor s_desc(float_type,
                                        ml_drift::TensorStorageType::kBuffer,
                                        ml_drift::Layout::kLinear);
      s_desc.SetBHWCShape(
          ml_drift::BHWC(1, 1, 1, static_cast<int>(total_blocks_u64)));
      s_desc.UploadData(bq->scales.data());
      LRT_TENSOR_ASSIGN_OR_RETURN(
          MlDriftTensorHandle s_handle,
          AddOrReuseConstBufferDescriptor(ctx, s_key, std::move(s_desc)));
      std::optional<MlDriftTensorHandle> zp_handle;
      if (!bq->zero_points.IsSymmetric()) {
        ml_drift::TensorDescriptor zp_desc(float_type,
                                           ml_drift::TensorStorageType::kBuffer,
                                           ml_drift::Layout::kLinear);
        zp_desc.SetBHWCShape(
            ml_drift::BHWC(1, 1, 1, static_cast<int>(total_blocks_u64)));
        std::vector<float> zps(total_blocks, 0.0f);
        LRT_TENSOR_RETURN_IF_ERROR(
            bq->zero_points.Visit(bq->scales.size(), [&](auto zp_view) {
              for (size_t i = 0; i < total_blocks; ++i) {
                zps[i] = static_cast<float>(zp_view[i]);
              }
            }));
        zp_desc.UploadData(zps.data());
        LRT_TENSOR_ASSIGN_OR_RETURN(
            zp_handle,
            AddOrReuseConstBufferDescriptor(ctx, zp_key, std::move(zp_desc)));
      }
      return MoeConstantWeightHandles{
          .mode = MoeWeightMode::kInt8Block32,
          .weight_handle = w_handle,
          .scale_handle = s_handle,
          .zero_point_handle = zp_handle,
      };
    }
    if (cols % 16 == 0) {
      if (auto pcq =
              info.quantization->As<const PerChannelAffineQuantization>();
          pcq.ok() && pcq->quantized_dimension == 0 &&
          pcq->zero_points.IsSymmetric()) {
        if (pcq->scales.size() != static_cast<size_t>(rows) &&
            pcq->scales.size() != 1) {
          return absl::InvalidArgumentError(
              absl::StrCat("MoE I8 weight '", info.name, "' has ",
                           pcq->scales.size(), " scales, expected ", rows));
        }
        const std::string w_key =
            info.name.empty() ? ""
                              : absl::StrCat(info.name, ":moe_i8_w", shape_key);
        const std::string s_key =
            info.name.empty()
                ? ""
                : absl::StrCat(info.name,
                               ":moe_i8_s:", static_cast<int>(float_type),
                               shape_key);
        if (auto cached = TryReuseCachedMoeHandles(
                ctx, MoeWeightMode::kInt8PerChannel, w_key, s_key, "",
                /*require_zp=*/false);
            cached.has_value()) {
          return *cached;
        }
        if (info.buffer == nullptr) {
          return absl::InvalidArgumentError(absl::StrCat(
              "MoE weight '", info.name, "' must be a constant tensor"));
        }
        const MoeHostDataReleaser buf_releaser(info.buffer.get());

        const uint64_t num_int4_u64 = total_elems_u64 / 16;
        const uint64_t padded_scales_u64 =
            ((uint64_t{static_cast<uint32_t>(rows)} + 3) / 4) * 4;
        if (!fits_int(num_int4_u64 * 4) || !fits_size_t(total_elems_u64) ||
            !fits_int(padded_scales_u64) ||
            !fits_size_t(padded_scales_u64 * sizeof(float))) {
          return too_large("I8 weights");
        }
        const size_t total_elems = static_cast<size_t>(total_elems_u64);
        const size_t padded_scales = static_cast<size_t>(padded_scales_u64);
        ml_drift::TensorDescriptor w_desc(ml_drift::DataType::kInt32,
                                          ml_drift::TensorStorageType::kBuffer,
                                          ml_drift::Layout::kLinear);
        w_desc.SetBHWCShape(
            ml_drift::BHWC(1, 1, 1, static_cast<int>(num_int4_u64 * 4)));
        {
          LockedBufferSpan<const std::byte> locked = info.buffer->Lock();
          if (locked.size() != total_elems) {
            return absl::InvalidArgumentError(absl::StrCat(
                "MoE I8 weight '", info.name, "' byte size mismatch: got ",
                locked.size(), ", expected ", total_elems));
          }
          PrefaultPagesInParallel(locked.data(), locked.size());
          w_desc.UploadDataRaw(
              absl::MakeConstSpan(locked.data(), locked.size()));
        }
        LRT_TENSOR_ASSIGN_OR_RETURN(
            MlDriftTensorHandle w_handle,
            AddOrReuseConstBufferDescriptor(ctx, w_key, std::move(w_desc)));

        ml_drift::TensorDescriptor s_desc(float_type,
                                          ml_drift::TensorStorageType::kBuffer,
                                          ml_drift::Layout::kLinear);
        s_desc.SetBHWCShape(
            ml_drift::BHWC(1, 1, 1, static_cast<int>(padded_scales_u64)));
        std::vector<float> scales_padded(padded_scales, 0.0f);
        if (pcq->scales.size() == 1) {
          std::fill_n(scales_padded.begin(), rows, pcq->scales[0]);
        } else {
          std::copy(pcq->scales.begin(), pcq->scales.end(),
                    scales_padded.begin());
        }
        s_desc.UploadData(scales_padded.data());
        LRT_TENSOR_ASSIGN_OR_RETURN(
            MlDriftTensorHandle s_handle,
            AddOrReuseConstBufferDescriptor(ctx, s_key, std::move(s_desc)));
        return MoeConstantWeightHandles{
            .mode = MoeWeightMode::kInt8PerChannel,
            .weight_handle = w_handle,
            .scale_handle = s_handle,
        };
      }
    }
  }

  // Float path (or quantized fallback for tiny test dimensions).
  const std::string w_key =
      info.name.empty()
          ? ""
          : absl::StrCat(info.name, ":moe_f_w:", static_cast<int>(float_type),
                         shape_key);
  if (!w_key.empty()) {
    auto it = ctx.weight_name_to_handle.find(w_key);
    if (it != ctx.weight_name_to_handle.end()) {
      return MoeConstantWeightHandles{
          .mode = MoeWeightMode::kFloat,
          .weight_handle = it->second,
          .scale_handle = std::nullopt,
      };
    }
    if (ctx.shared_weight_descriptors != nullptr) {
      auto shared_it = ctx.shared_weight_descriptors->find(w_key);
      if (shared_it != ctx.shared_weight_descriptors->end()) {
        MlDriftTensorHandle handle = ctx.gpu_model_builder->AddConstantTensor(
            CopyDescriptorWithoutData(shared_it->second));
        ctx.weight_name_to_handle.insert({w_key, handle});
        return MoeConstantWeightHandles{
            .mode = MoeWeightMode::kFloat,
            .weight_handle = handle,
            .scale_handle = std::nullopt,
        };
      }
    }
  }
  if (info.buffer == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrCat("MoE weight '", info.name, "' must be a constant tensor"));
  }
  BlockwiseQuantization* float_bwq = nullptr;
  if (info.quantization != nullptr) {
    if (absl::StatusOr<BlockwiseQuantization&> bwq =
            info.quantization->As<BlockwiseQuantization>();
        bwq.ok()) {
      float_bwq = &*bwq;
    }
  }
  const MoeHostDataReleaser float_releaser(info.buffer.get(), float_bwq);
  if (!fits_int(total_elems_u64) ||
      !fits_size_t(total_elems_u64 * sizeof(float))) {
    return too_large("float weights");
  }
  const size_t total_elems = static_cast<size_t>(total_elems_u64);
  ml_drift::TensorDescriptor w_desc(float_type,
                                    ml_drift::TensorStorageType::kBuffer,
                                    ml_drift::Layout::kLinear);
  w_desc.SetBHWCShape(ml_drift::BHWC(1, 1, 1, static_cast<int>(total_elems)));
  {
    LockedBufferSpan<const std::byte> locked = info.buffer->Lock();
    PrefaultPagesInParallel(locked.data(), locked.size());
    if (info.type == Type::kFP32) {
      const absl::Span<const float> src = locked.As<const float>();
      if (src.size() != total_elems) {
        return absl::InvalidArgumentError(
            absl::StrCat("MoE FP32 weight '", info.name, "' size mismatch"));
      }
      w_desc.UploadData(src.data());
    } else if (info.type == Type::kFP16) {
      const absl::Span<const fp16_t> src = locked.As<const fp16_t>();
      if (src.size() != total_elems) {
        return absl::InvalidArgumentError(
            absl::StrCat("MoE FP16 weight '", info.name, "' size mismatch"));
      }
      std::vector<float> fp32(total_elems);
      for (size_t i = 0; i < total_elems; ++i) {
        fp32[i] = static_cast<float>(src[i]);
      }
      w_desc.UploadData(fp32.data());
    } else if (info.type == Type::kI8) {
      if (info.quantization == nullptr) {
        return absl::InvalidArgumentError(absl::StrCat(
            "MoE I8 weight '", info.name, "' missing quantization"));
      }
      const absl::Span<const int8_t> src = locked.As<const int8_t>();
      if (src.size() != total_elems) {
        return absl::InvalidArgumentError(
            absl::StrCat("MoE I8 weight '", info.name, "' size mismatch"));
      }
      std::vector<float> fp32(total_elems);
      if (auto pcq =
              info.quantization->As<const PerChannelAffineQuantization>();
          pcq.ok()) {
        if (pcq->quantized_dimension != 0) {
          return absl::InvalidArgumentError(
              absl::StrCat("MoE I8 weight '", info.name,
                           "' requires quantized_dimension == 0, got ",
                           pcq->quantized_dimension));
        }
        if (pcq->scales.size() != 1 &&
            pcq->scales.size() != static_cast<size_t>(rows)) {
          return absl::InvalidArgumentError(
              absl::StrCat("MoE I8 weight '", info.name, "' has ",
                           pcq->scales.size(), " scales, expected ", rows));
        }
        LRT_TENSOR_ASSIGN_OR_RETURN(const std::vector<float> zero_points,
                                    pcq->zero_points.CopyAs<float>(rows));
        for (int r = 0; r < rows; ++r) {
          const float scale =
              pcq->scales.size() == 1 ? pcq->scales[0] : pcq->scales[r];
          const float zp = zero_points[r];
          for (int c = 0; c < cols; ++c) {
            fp32[static_cast<size_t>(r) * cols + c] =
                (static_cast<float>(src[static_cast<size_t>(r) * cols + c]) -
                 zp) *
                scale;
          }
        }
      } else {
        LRT_TENSOR_ASSIGN_OR_RETURN(
            const BlockwiseQuantization& bq,
            info.quantization->As<const BlockwiseQuantization>());
        bq.EnsureMaterialized();
        if (bq.quantized_dimension != 0 || bq.block_size <= 0 ||
            cols % bq.block_size != 0) {
          return absl::InvalidArgumentError(absl::StrCat(
              "MoE I8 weight '", info.name, "' invalid block_size"));
        }
        const int blocks_per_row = cols / bq.block_size;
        const uint64_t total_blocks_u64 =
            uint64_t{static_cast<uint32_t>(rows)} *
            uint64_t{static_cast<uint32_t>(blocks_per_row)};
        if (!fits_size_t(total_blocks_u64)) return too_large("I8 blocks");
        const size_t total_blocks = static_cast<size_t>(total_blocks_u64);
        if (bq.scales.size() < total_blocks) {
          return absl::InvalidArgumentError(absl::StrCat(
              "MoE I8 weight '", info.name, "' has ", bq.scales.size(),
              " scales, expected at least ", total_blocks));
        }
        LRT_TENSOR_RETURN_IF_ERROR(
            bq.zero_points.Visit(total_blocks, [&](auto zp_view) {
              for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < cols; ++c) {
                  const size_t blk_idx =
                      static_cast<size_t>(r) * blocks_per_row +
                      c / bq.block_size;
                  const float zp = static_cast<float>(zp_view[blk_idx]);
                  fp32[static_cast<size_t>(r) * cols + c] =
                      (static_cast<float>(
                           src[static_cast<size_t>(r) * cols + c]) -
                       zp) *
                      bq.scales[blk_idx];
                }
              }
            }));
      }
      w_desc.UploadData(fp32.data());
    } else {
      return absl::UnimplementedError(
          absl::StrCat("Unsupported MoE weight type ",
                       static_cast<int>(info.type), " for ", info.name));
    }
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(
      MlDriftTensorHandle w_handle,
      AddOrReuseConstBufferDescriptor(ctx, w_key, std::move(w_desc)));
  return MoeConstantWeightHandles{
      .mode = MoeWeightMode::kFloat,
      .weight_handle = w_handle,
      .scale_handle = std::nullopt,
  };
}

// Uploads a 1-D constant FP32 per-expert vector (`[num_experts]`, e.g. routing
// `expert_bias` or `per_expert_scale`), padded to a 4-element `float4` boundary
// with `pad_val` and cached in `SharedWeightsCache` under `cache_suffix`.
absl::StatusOr<MlDriftTensorHandle> UploadMoeExpertVectorConstant(
    MlDriftBuildContext& ctx, const graph::Tensor& tensor, int num_experts,
    float pad_val, absl::string_view role_label,
    absl::string_view cache_suffix) {
  LRT_TENSOR_ASSIGN_OR_RETURN(const graph::TensorInformation& info,
                              graph::GetInfo(tensor));
  if (info.buffer == nullptr || info.type != Type::kFP32 ||
      Product(info.shape) != num_experts) {
    return absl::InvalidArgumentError(
        absl::StrCat("SparseMoeGatedMlp ", role_label,
                     " must be a constant FP32 [num_experts] tensor"));
  }
  const size_t padded_len = ((static_cast<size_t>(num_experts) + 3) / 4) * 4;
  const std::string key =
      info.name.empty() ? "" : absl::StrCat(info.name, cache_suffix);
  ml_drift::TensorDescriptor desc(ml_drift::DataType::kFloat32,
                                  ml_drift::TensorStorageType::kBuffer,
                                  ml_drift::Layout::kLinear);
  desc.SetBHWCShape(ml_drift::BHWC(1, 1, 1, padded_len));
  std::vector<float> vals(padded_len, pad_val);
  {
    LockedBufferSpan<const std::byte> locked = info.buffer->Lock();
    const absl::Span<const float> src = locked.As<const float>();
    if (src.size() != static_cast<size_t>(num_experts)) {
      return absl::InvalidArgumentError(
          absl::StrCat("SparseMoeGatedMlp ", role_label, " '", info.name,
                       "' size mismatch"));
    }
    std::copy_n(src.data(), num_experts, vals.data());
  }
  desc.UploadData(vals.data());
  return AddOrReuseConstBufferDescriptor(ctx, key, std::move(desc));
}

// Appends UCL shader statements that read a scalar `float <scalar_var>` at
// linear element `<idx_expr>` (with precomputed `<lane_expr> = (<idx_expr>) %
// 4`) from `float4`-packed buffer `args.<buf_arg>`.
void AppendReadPaddedFloatScalar(std::string* code, absl::string_view indent,
                                 absl::string_view scalar_var,
                                 absl::string_view buf_arg,
                                 absl::string_view idx_expr,
                                 absl::string_view lane_expr) {
  absl::StrAppend(
      code, indent, "float ", scalar_var, ";\n", indent, "{\n", indent,
      "  float4 lrt_v = ucl::Convert<float4>(args.", buf_arg, ".Read((",
      idx_expr, ") / 4));\n", indent, "  int lrt_c = (", lane_expr, ");\n",
      indent, "  ", scalar_var, " = lrt_v.w;\n", indent,
      "  if (lrt_c == 0) {\n", indent, "    ", scalar_var, " = lrt_v.x;\n",
      indent, "  } else if (lrt_c == 1) {\n", indent, "    ", scalar_var,
      " = lrt_v.y;\n", indent, "  } else if (lrt_c == 2) {\n", indent, "    ",
      scalar_var, " = lrt_v.z;\n", indent, "  }\n", indent, "}\n");
}

// Appends UCL shader statements that deinterleave `float4 x0..x7` into 4
// even-index (`xe0..xe3`) and 4 odd-index (`xo0..xo3`) `float4` vectors so
// FP-pipe INT4 nibble unpack (`lo = even`, `hi = odd`) accumulates without
// integer bit-shifts.
void AppendDeinterleaveX0To7(std::string* code, absl::string_view indent) {
  absl::StrAppend(
      code, indent, "float4 xe0 = ucl::Init<float4>(x0.x, x0.z, x1.x, x1.z);\n",
      indent, "float4 xo0 = ucl::Init<float4>(x0.y, x0.w, x1.y, x1.w);\n",
      indent, "float4 xe1 = ucl::Init<float4>(x2.x, x2.z, x3.x, x3.z);\n",
      indent, "float4 xo1 = ucl::Init<float4>(x2.y, x2.w, x3.y, x3.w);\n",
      indent, "float4 xe2 = ucl::Init<float4>(x4.x, x4.z, x5.x, x5.z);\n",
      indent, "float4 xo2 = ucl::Init<float4>(x4.y, x4.w, x5.y, x5.w);\n",
      indent, "float4 xe3 = ucl::Init<float4>(x6.x, x6.z, x7.x, x7.z);\n",
      indent, "float4 xo3 = ucl::Init<float4>(x6.y, x6.w, x7.y, x7.w);\n");
}

// Appends UCL shader statements that unpack 32 signed 4-bit weights from
// `int4 <q_var>` (8 little-endian nibbles per `int32` lane), dot them against
// `x0..x7` (`float4`) (or pre-deinterleaved `xe0..xe3`, `xo0..xo3` on Metal /
// OpenCL FP-pipe unpack), optionally subtract `<zp_expr> * x_sum`, scale by
// `<scale_expr>`, and accumulate into `<acc_var>`.
void AppendInt4Block32DequantDot(std::string* code, absl::string_view indent,
                                 absl::string_view acc_var,
                                 absl::string_view q_var,
                                 absl::string_view scale_expr,
                                 absl::string_view zp_expr = "",
                                 const ml_drift::GpuInfo* gpu_info = nullptr,
                                 bool use_opencl_bitmask = false) {
  static constexpr char kComps[] = {'x', 'y', 'z', 'w'};
  if (gpu_info != nullptr &&
      (gpu_info->IsApiMetal() || gpu_info->IsApiOpenCl())) {
    const bool is_metal = gpu_info->IsApiMetal();
    absl::StrAppend(code, indent, "{\n", indent,
                    "  float4 acc4 = ucl::Init<float4>(0.0f);\n");
    for (int c = 0; c < 4; ++c) {
      const absl::string_view comp(&kComps[c], 1);
      if (is_metal) {
        absl::StrAppend(
            code, indent, "  {\n", indent,
            "    half4 bh = ucl::Convert<half4>("
            "ucl::Reinterpret<uint, uchar4>("
            "ucl::Reinterpret<int, uint>(",
            q_var, ".", comp, ") ^ 0x88888888u));\n", indent,
            "    half4 hi = floor(bh * 0.0625h);\n", indent,
            "    half4 lo = fma(hi, half4(-16.0h), bh - half4(8.0h));\n",
            indent, "    hi -= half4(8.0h);\n", indent,
            "    acc4 = fma(ucl::Convert<float4>(lo), xe", c,
            ", fma(ucl::Convert<float4>(hi), xo", c, ", acc4));\n", indent,
            "  }\n");
      } else if (use_opencl_bitmask) {
        absl::StrAppend(
            code, indent, "  {\n", indent,
            "    uint ux = ucl::Reinterpret<int, uint>(", q_var, ".", comp,
            ") ^ 0x88888888u;\n", indent,
            "    float4 lo = ucl::Convert<float4>("
            "ucl::Reinterpret<uint, uchar4>(ux & 0x0F0F0F0Fu));\n",
            indent,
            "    float4 hi = ucl::Convert<float4>("
            "ucl::Reinterpret<uint, uchar4>((ux >> 4u) & 0x0F0F0F0Fu));\n",
            indent, "    acc4 = fma(lo, xe", c, ", fma(hi, xo", c,
            ", acc4));\n", indent, "  }\n");
      } else {
        absl::StrAppend(
            code, indent, "  {\n", indent,
            "    float4 bh = ucl::Convert<float4>("
            "ucl::Reinterpret<uint, uchar4>("
            "ucl::Reinterpret<int, uint>(",
            q_var, ".", comp, ") ^ 0x88888888u));\n", indent,
            "    float4 hi = floor(bh * 0.0625f);\n", indent,
            "    float4 lo = fma(hi, ucl::Init<float4>(-16.0f), "
            "bh - ucl::Init<float4>(8.0f));\n",
            indent, "    hi -= ucl::Init<float4>(8.0f);\n", indent,
            "    acc4 = fma(lo, xe", c, ", fma(hi, xo", c, ", acc4));\n",
            indent, "  }\n");
      }
    }
    absl::StrAppend(code, indent, "  ", acc_var, " += (", scale_expr,
                    ") * (((acc4.x + acc4.y) + (acc4.z + acc4.w))");
    if (!is_metal && use_opencl_bitmask) {
      if (zp_expr.empty()) {
        absl::StrAppend(code, " - 8.0f * x_sum");
      } else {
        absl::StrAppend(code, " - (8.0f + (", zp_expr, ")) * x_sum");
      }
    } else if (!zp_expr.empty()) {
      absl::StrAppend(code, " - (", zp_expr, ") * x_sum");
    }
    absl::StrAppend(code, ");\n", indent, "}\n");
    return;
  }
  absl::StrAppend(code, indent, "{\n");
  for (int c = 0; c < 4; ++c) {
    const absl::string_view comp(&kComps[c], 1);
    absl::StrAppend(
        code, indent, "  float4 w", c * 2,
        " = ucl::Convert<float4>(ucl::Init<int4>((", q_var, ".", comp,
        " << 28u) >> 28u, (", q_var, ".", comp, " << 24u) >> 28u, (", q_var,
        ".", comp, " << 20u) >> 28u, (", q_var, ".", comp,
        " << 16u) >> 28u));\n", indent, "  float4 w", c * 2 + 1,
        " = ucl::Convert<float4>(ucl::Init<int4>((", q_var, ".", comp,
        " << 12u) >> 28u, (", q_var, ".", comp, " << 8u) >> 28u, (", q_var, ".",
        comp, " << 4u) >> 28u, ", q_var, ".", comp, " >> 28u));\n");
  }
  absl::StrAppend(code, indent, "  ", acc_var, " += (", scale_expr,
                  ") * (dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3) "
                  "+ dot(x4, w4) + dot(x5, w5) + dot(x6, w6) + dot(x7, w7)");
  if (!zp_expr.empty()) {
    absl::StrAppend(code, " - (", zp_expr, ") * x_sum");
  }
  absl::StrAppend(code, ");\n", indent, "}\n");
}

// Appends UCL shader statements that unpack 16 signed 8-bit weights from
// `int4 <q_var>` (4 little-endian bytes per `int32` lane) and accumulate their
// dot product against `x<x_base>..x<x_base + 3>` into `<acc_var>`.
void AppendInt8Pack16Dot(std::string* code, absl::string_view indent,
                         absl::string_view acc_var, absl::string_view q_var,
                         int x_base) {
  static constexpr char kComps[] = {'x', 'y', 'z', 'w'};
  absl::StrAppend(code, indent, "{\n");
  for (int c = 0; c < 4; ++c) {
    const absl::string_view comp(&kComps[c], 1);
    absl::StrAppend(code, indent, "  float4 w", c,
                    " = ucl::Convert<float4>(ucl::Init<int4>((", q_var, ".",
                    comp, " << 24u) >> 24u, (", q_var, ".", comp,
                    " << 16u) >> 24u, (", q_var, ".", comp, " << 8u) >> 24u, ",
                    q_var, ".", comp, " >> 24u));\n");
  }
  absl::StrAppend(code, indent, "  ", acc_var, " += dot(x", x_base + 0,
                  ", w0) + dot(x", x_base + 1, ", w1) + dot(x", x_base + 2,
                  ", w2) + dot(x", x_base + 3, ", w3);\n", indent, "}\n");
}

// Appends UCL shader statements that unpack 32 signed 8-bit weights from
// `int4 <q0_var>, <q1_var>`, dot them against `x0..x7`, optionally subtract
// `<zp_expr> * x_sum`, scale by `<scale_expr>`, and add into `<acc_var>`.
void AppendInt8Block32DequantDot(std::string* code, absl::string_view indent,
                                 absl::string_view acc_var,
                                 absl::string_view q0_var,
                                 absl::string_view q1_var,
                                 absl::string_view scale_expr,
                                 absl::string_view zp_expr = "") {
  const std::string inner_indent = absl::StrCat(indent, "  ");
  absl::StrAppend(code, indent, "{\n", inner_indent, "float blk_dot = 0.0f;\n");
  AppendInt8Pack16Dot(code, inner_indent, "blk_dot", q0_var, /*x_base=*/0);
  AppendInt8Pack16Dot(code, inner_indent, "blk_dot", q1_var, /*x_base=*/4);
  absl::StrAppend(code, inner_indent, acc_var, " += (", scale_expr,
                  ") * (blk_dot");
  if (!zp_expr.empty()) {
    absl::StrAppend(code, " - (", zp_expr, ") * x_sum");
  }
  absl::StrAppend(code, ");\n", indent, "}\n");
}

// Pairs per expert tile of the scalar token-grouped (prefill) expert kernels:
// every expert weight row read from memory is applied to up to this many
// (token, slot) pairs.
constexpr int kMoeGroupTile = 8;
static_assert(kMoeGroupTile == GroupedMoeKernels{}.tile);

// Minimum number of tokens for the token-grouped expert kernels; shorter
// sequences (decode, short verify chunks) keep the per-token GEMV kernels.
// Overridable with `LRT_MOE_GROUPED_MIN_TOKENS` (e.g. `2` to force the grouped
// kernels in tests, a huge value to disable them); single-token passes always
// use the per-token kernels.
int MoeGroupedMinTokens() {
  int value = 64;
  if (const char* env = std::getenv("LRT_MOE_GROUPED_MIN_TOKENS");
      env != nullptr) {
    int parsed = 0;
    if (absl::SimpleAtoi(env, &parsed)) value = parsed;
  }
  return value;
}

// Input channels dequantized together by the token-grouped expert kernels:
// one INT4 block (32), one INT8 pack (16) or 4 float slices (16).
int MoeGroupInputs(MoeWeightMode mode) {
  return mode == MoeWeightMode::kInt4Block32 ? 32 : 16;
}

// Input channels staged per pass through local memory by the token-grouped
// expert kernels: the largest of 256 / 128 / 64 / 32 / 16 that is a multiple of
// `group` and divides `k`, or 0 if there is none.
int MoeGroupChunk(int k, int group) {
  for (int chunk : {256, 128, 64, 32, 16}) {
    if (chunk % group == 0 && k % chunk == 0) return chunk;
  }
  return 0;
}

// Emits `float4 act = <activation>(gv);` (tanh-approximated GeLU or SiLU) at
// `indent` for the gated expert MLPs.
std::string EmitGatedActivation(bool gelu, absl::string_view indent) {
  if (gelu) {
    return absl::StrCat(
        indent, "float4 g3_v = gv * gv * gv;\n", indent,
        "float4 inner = 0.7978845608f * (gv + 0.044715f * g3_v);\n", indent,
        "float4 act = 0.5f * gv * (ucl::Init<float4>(1.0f) + tanh(inner));\n");
  }
  return absl::StrCat(
      indent, "float4 act = gv / (ucl::Init<float4>(1.0f) + exp(-gv));\n");
}

// Emits statements loading, for row `row` (an expression) and input channel
// group `blk` (`MoeGroupInputs(mode)` channels) of the expert matrix
// `args.<w>` (scales `args.<s>`, `args.w_stride` blocks / packs / slices per
// row), the quantized group `raw<sfx>` and its scale `sc<sfx>` (nothing for
// float weights).
std::string EmitMoeGroupPrep(MoeWeightMode mode, absl::string_view w,
                             absl::string_view s, absl::string_view row,
                             absl::string_view blk, absl::string_view sfx,
                             int scale_blocks_per_group = 1) {
  if (mode != MoeWeightMode::kInt4Block32 &&
      mode != MoeWeightMode::kInt8PerChannel) {
    return "";
  }
  const bool int4 = mode == MoeWeightMode::kInt4Block32;
  const int scale_div = int4 ? std::max(1, scale_blocks_per_group) : 1;
  const std::string idx = absl::StrCat("(", row, ") * args.w_stride + ", blk);
  const std::string sidx =
      int4 ? ScaleBlockIndexExpr(absl::StrCat("bi", sfx), scale_div)
           : absl::StrCat("(", row, ")");
  std::string code;
  absl::StrAppend(&code, "          int bi", sfx, " = ", idx, ";\n");
  absl::StrAppend(
      &code, "          float4 sv", sfx, " = ucl::Convert<float4>(args.", s,
      ".Read(", sidx, " / 4));\n", "          int sci", sfx, " = ", sidx,
      " % 4;\n", "          float sc", sfx, " = sv", sfx, ".w;\n",
      "          if (sci", sfx, " == 0) {\n", "            sc", sfx, " = sv",
      sfx, ".x;\n", "          } else if (sci", sfx, " == 1) {\n",
      "            sc", sfx, " = sv", sfx, ".y;\n", "          } else if (sci",
      sfx, " == 2) {\n", "            sc", sfx, " = sv", sfx, ".z;\n",
      "          }\n", "          int4 raw", sfx, " = args.", w, ".Read(bi",
      sfx, ");\n");
  return code;
}

// Expression of the dequantized `float4` weights of input slice `q` of the
// group prepared by `EmitMoeGroupPrep(..., sfx)` (float weights read
// `args.<w>` directly).
std::string MoeGroupSliceExpr(MoeWeightMode mode, absl::string_view w,
                              absl::string_view row, absl::string_view blk,
                              int q, absl::string_view sfx) {
  const char* comps[4] = {"x", "y", "z", "w"};
  if (mode == MoeWeightMode::kInt4Block32) {
    const std::string v = absl::StrCat("raw", sfx, ".", comps[q / 2]);
    const int base = q % 2 == 0 ? 28 : 12;
    return absl::StrCat("sc", sfx, " * ucl::Convert<float4>(ucl::Init<int4>((",
                        v, " << ", base, "u) >> 28u, (", v, " << ", base - 4,
                        "u) >> 28u, (", v, " << ", base - 8, "u) >> 28u, (", v,
                        " << ", base - 12, "u) >> 28u))");
  }
  if (mode == MoeWeightMode::kInt8PerChannel) {
    const std::string v = absl::StrCat("raw", sfx, ".", comps[q]);
    return absl::StrCat("sc", sfx, " * ucl::Convert<float4>(ucl::Init<int4>((",
                        v, " << 24u) >> 24u, (", v, " << 16u) >> 24u, (", v,
                        " << 8u) >> 24u, ", v, " >> 24u))");
  }
  return absl::StrCat("ucl::Convert<float4>(args.", w, ".Read((", row,
                      ") * args.w_stride + 4 * (", blk, ") + ", q, "))");
}

int MoeWeightStride(MoeWeightMode mode, int k) {
  switch (mode) {
    case MoeWeightMode::kInt4Block32:
      return k / 32;
    case MoeWeightMode::kInt8PerChannel:
    case MoeWeightMode::kInt8Block32:
      return k / 16;
    default:
      return k / 4;
  }
}

// Weight / scale argument names of one grouped expert projection matrix.
struct MoeGroupedMat {
  std::string w, s;
  int scale_blocks_per_group = 1;
};

// Grouped projection kernels: 64-thread workgroups own 128 output rows (32
// output slices of 4 rows) of one expert for one tile of up to
// `kMoeGroupTile` (token, slot) pairs routed to it, so every dequantized
// weight slice feeds several pairs straight from registers. The tile's input
// rows are staged through local memory in `chunk`-channel passes. `mats` holds
// two matrices (gate / up, `split_tokens = false`: the two 32-lane halves
// each own one matrix for all pairs and exchange results through local
// memory) or one (down, `split_tokens = true`: both halves own the same rows
// and split the pairs). Sketch of the generated kernel for gate / up with
// float weights:
//
//   tile = group_id.y; (e, start, count) = tiles[tile];
//   if (count == 0) return;                  // padding tile
//   s_out = group_id.x * 32 + tid % 32;      // output slice (4 rows)
//   tok_t[j], tok_k[j] = order[start + j]    // pairs of the tile, j < count
//   for (c = 0; c < k / chunk; ++c) {        // input channel chunks
//     barrier; xs[j][:] = x[tok_t[j]][c * chunk ...]; barrier;
//     w = (tid < 32 ? gate_w : up_w)[e][s_out * 4 + m][c * chunk ...];
//     a_m_j += dot(w, xs[j]);                // m < 4 rows, j < tile pairs
//   }
//   up half -> local memory; gate half: out[j] = act(a_gate) * a_up.
std::string EmitScalarGroupedBody(MoeWeightMode mode, int k, int chunk,
                                  const std::vector<MoeGroupedMat>& mats,
                                  bool split_tokens,
                                  absl::string_view load_row) {
  const int chunk_slices = chunk / 4;
  const int group = MoeGroupInputs(mode);
  const int group_slices = group / 4;
  // Pairs per thread, and whether the halves pick a matrix each.
  const int tpt = split_tokens ? kMoeGroupTile / 2 : kMoeGroupTile;
  // `moe_up_swiglu_grouped` passes gate / up (one per half of the
  // workgroup); `moe_down_grouped` passes down and splits the tokens.
  ABSL_DCHECK_EQ(mats.size(), split_tokens ? 1u : 2u);
  const bool two = !split_tokens;
  std::string code = absl::StrCat(
      "  int tid = ucl::GetLocalId<0>();\n"
      "  int jb = ",
      split_tokens ? absl::StrCat("(tid / 32) * ", tpt) : std::string("0"),
      ";\n"
      "  int s_out = ucl::GetGroupId<0>() * 32 + tid % 32;\n"
      "  int tile = ucl::GetGroupId<1>();\n"
      "  int4 tinfo = args.tiles.Read(tile, 0, 0);\n"
      "  int e = tinfo.x;\n"
      "  int start = tinfo.y;\n"
      "  int count = tinfo.z;\n"
      // Padding tiles (uniform per workgroup) skip all barrier passes.
      "  if (count == 0) {\n"
      "    return;\n"
      "  }\n"
      "  __local float4 xs[",
      kMoeGroupTile * chunk_slices,
      "];\n"
      "  __local int tok_t[",
      kMoeGroupTile,
      "];\n"
      "  __local int tok_k[",
      kMoeGroupTile,
      "];\n"
      "  if (tid < ",
      kMoeGroupTile,
      ") {\n"
      "    int tt = 0;\n"
      "    int kk = 0;\n"
      "    if (tid < count) {\n"
      "      int4 ov = args.order.Read(start + tid, 0, 0);\n"
      "      tt = ov.y;\n"
      "      kk = ov.z;\n"
      "    }\n"
      "    tok_t[tid] = tt;\n"
      "    tok_k[tid] = kk;\n"
      "  }\n"
      "  int r0 = e * args.n_rows + min(s_out, args.n_slices - 1) * 4;\n");
  const int accs = split_tokens ? static_cast<int>(mats.size()) : 1;
  for (int mi = 0; mi < accs; ++mi) {
    for (int m = 0; m < 4; ++m) {
      for (int j = 0; j < tpt; ++j) {
        absl::StrAppend(&code, "  float a", mi, "_", m, "_", j, " = 0.0f;\n");
      }
    }
  }
  absl::StrAppend(&code, "  for (int c = 0; c < ", k / chunk,
                  "; ++c) {\n"
                  "    ucl::SyncThreads<WorkGroup, Local>();\n"
                  "    for (int i = tid; i < ",
                  kMoeGroupTile * chunk_slices,
                  "; i += 64) {\n"
                  "      int j = i / ",
                  chunk_slices,
                  ";\n"
                  "      float4 xv = ucl::Init<float4>(0.0f);\n"
                  "      if (j < count) {\n"
                  "        xv = ",
                  load_row,
                  ";\n"
                  "      }\n"
                  "      xs[i] = xv;\n"
                  "    }\n"
                  "    ucl::SyncThreads<WorkGroup, Local>();\n"
                  "    if (jb < count) {\n"
                  "      for (int b = 0; b < ",
                  chunk / group,
                  "; ++b) {\n"
                  "        int blk = c * ",
                  chunk / group, " + b;\n");
  // Matrices handled by every thread (split tokens), or by each half.
  std::vector<std::vector<int>> branches;
  if (two) {
    branches = {{0}, {1}};
  } else {
    branches.emplace_back();
    for (size_t mi = 0; mi < mats.size(); ++mi) {
      branches.back().push_back(static_cast<int>(mi));
    }
  }
  for (size_t bi = 0; bi < branches.size(); ++bi) {
    if (two) {
      absl::StrAppend(
          &code, bi == 0 ? "        if (tid < 32) {\n" : "        } else {\n");
    } else {
      absl::StrAppend(&code, "        {\n");
    }
    for (int mi : branches[bi]) {
      for (int m = 0; m < 4; ++m) {
        absl::StrAppend(
            &code, EmitMoeGroupPrep(mode, mats[mi].w, mats[mi].s,
                                    absl::StrCat("r0 + ", m), "blk",
                                    absl::StrCat("_", mi, "_", m),
                                    mats[mi].scale_blocks_per_group));
      }
    }
    for (int qi = 0; qi < group_slices; ++qi) {
      for (int j = 0; j < tpt; ++j) {
        absl::StrAppend(&code, "          float4 x", qi, "_", j, " = xs[(jb + ",
                        j, ") * ", chunk_slices, " + b * ", group_slices, " + ",
                        qi, "];\n");
      }
      for (int mi : branches[bi]) {
        const int acc = split_tokens ? mi : 0;
        for (int m = 0; m < 4; ++m) {
          absl::StrAppend(
              &code, "          {\n", "            float4 w = ",
              MoeGroupSliceExpr(mode, mats[mi].w, absl::StrCat("r0 + ", m),
                                "blk", qi, absl::StrCat("_", mi, "_", m)),
              ";\n");
          for (int j = 0; j < tpt; ++j) {
            absl::StrAppend(&code, "            a", acc, "_", m, "_", j,
                            " += dot(x", qi, "_", j, ", w);\n");
          }
          absl::StrAppend(&code, "          }\n");
        }
      }
    }
  }
  absl::StrAppend(&code,
                  "        }\n"
                  "      }\n"
                  "    }\n"
                  "  }\n");
  return code;
}

// Stores the accumulators of matrix `mi` to `ost` as `[pair][row % 128]`
// (FP32), followed by a barrier.
std::string EmitWaveMoeStore(int tile, int mi) {
  std::string code;
  for (int nb = 0; nb < 4; ++nb) {
    for (int mb = 0; mb < tile / 8; ++mb) {
      absl::StrAppend(&code, "  ucl::WaveMatrixStore(acc", mi, "_", nb, "_", mb,
                      ", ost, ", mb * 8 * 128, " + sg * 32 + ", nb * 8,
                      ", 128);\n");
    }
  }
  absl::StrAppend(&code, "  ucl::SyncThreads<WorkGroup, Local>();\n");
  return code;
}

// Body of the SIMD-group matrix grouped projection kernels (see
// `AddGroupedMoeExperts`) for `tile`-pair tiles staged in `ch`-channel passes
// over `k` input channels. `mats`: weight / scale argument names (2 for gate /
// up). `load_row` reads input slice `q` of pair `j` (float4). Leaves the FP32
// accumulators `acc<mat>_<nb>_<mb>`, `ost` / `ost4` (over the weight staging
// buffer, for `EmitWaveMoeStore`) and `row_base` / `count` / `tok_t` / `tok_k`
// for the epilogue.
std::string EmitWaveMoeBody(int tile, int ch, int k,
                            const std::vector<MoeGroupedMat>& mats,
                            absl::string_view load_row) {
  const int nm = static_cast<int>(mats.size());
  std::string code = absl::StrCat(
      "  int tid = ucl::GetLocalId<0>();\n"
      "  int sg = tid / 32;\n"
      "  int l = tid % 32;\n"
      "  int tile = ucl::GetGroupId<1>();\n"
      "  int4 tinfo = args.tiles.Read(tile, 0, 0);\n"
      "  int e = tinfo.x;\n"
      "  int start = tinfo.y;\n"
      "  int count = tinfo.z;\n"
      "  if (count == 0) {\n"
      "    return;\n"
      "  }\n"
      // 16-byte aligned: read as `half4` below.
      "  __local half xs[",
      tile * ch,
      "] __attribute__((aligned(16)));\n"
      "  __local half wst[",
      std::max(4 * nm * 32 * 32, 2 * 128 * tile),
      "] __attribute__((aligned(16)));\n"
      "  __local half4* xs4 = (__local half4*)xs;\n"
      "  __local half4* wst4 = (__local half4*)wst;\n"
      "  __local int tok_t[",
      tile,
      "];\n"
      "  __local int tok_k[",
      tile,
      "];\n"
      "  if (tid < ",
      tile,
      ") {\n"
      "    int tt = 0;\n"
      "    int kk = 0;\n"
      "    if (tid < count) {\n"
      "      int4 ov = args.order.Read(start + tid, 0, 0);\n"
      "      tt = ov.y;\n"
      "      kk = ov.z;\n"
      "    }\n"
      "    tok_t[tid] = tt;\n"
      "    tok_k[tid] = kk;\n"
      "  }\n"
      "  int row_base = ucl::GetGroupId<0>() * 128;\n"
      "  int rr = e * args.n_rows + row_base + sg * 32 + l;\n");
  const int mbs = tile / 8;
  for (int mi = 0; mi < nm; ++mi) {
    for (int nb = 0; nb < 4; ++nb) {
      for (int mb = 0; mb < mbs; ++mb) {
        absl::StrAppend(&code, "  ucl::wave_matrix<accum, float, 8, 8> acc", mi,
                        "_", nb, "_", mb,
                        " = ucl::wave_matrix<accum, float, 8, 8>(0.f);\n");
      }
    }
  }
  absl::StrAppend(&code, "  for (int c = 0; c < ", k / ch,
                  "; ++c) {\n"
                  "    ucl::SyncThreads<WorkGroup, Local>();\n"
                  "    for (int i = tid; i < ",
                  tile * ch / 4,
                  "; i += 128) {\n"
                  "      int j = i / ",
                  ch / 4,
                  ";\n"
                  "      float4 xv = ucl::Init<float4>(0.0f);\n"
                  "      if (j < count) {\n"
                  "        xv = ",
                  load_row,
                  ";\n"
                  "      }\n"
                  "      xs4[i] = ucl::Convert<half4>(xv);\n"
                  "    }\n"
                  "    for (int b = 0; b < ",
                  ch / 32,
                  "; ++b) {\n"
                  "      int blk = c * ",
                  ch / 32, " + b;\n");
  for (int mi = 0; mi < nm; ++mi) {
    absl::StrAppend(
        &code, "      {\n",
        EmitMoeGroupPrep(MoeWeightMode::kInt4Block32, mats[mi].w, mats[mi].s,
                         "rr", "blk", absl::StrCat("_", mi),
                         mats[mi].scale_blocks_per_group));
    for (int q = 0; q < 8; ++q) {
      absl::StrAppend(&code, "        wst4[((sg * ", nm, " + ", mi,
                      ") * 32 + l) * 8 + ", q, "] = ucl::Convert<half4>(",
                      MoeGroupSliceExpr(MoeWeightMode::kInt4Block32, mats[mi].w,
                                        "rr", "blk", q, absl::StrCat("_", mi)),
                      ");\n");
    }
    absl::StrAppend(&code, "      }\n");
  }
  absl::StrAppend(&code, "      ucl::SyncThreads<WorkGroup, Local>();\n");
  // Left matrices past the tile's pair count are skipped (uniform branch).
  for (int ks = 0; ks < 4; ++ks) {
    absl::StrAppend(&code, "      {\n");
    for (int mi = 0; mi < nm; ++mi) {
      for (int nb = 0; nb < 4; ++nb) {
        absl::StrAppend(&code, "        ucl::wave_matrix<right, half, 8, 8> w",
                        mi, "_", nb, ";\n", "        ucl::WaveMatrixLoad(w", mi,
                        "_", nb, ", wst, ((sg * ", nm, " + ", mi, ") * 32 + ",
                        nb * 8, ") * 32 + ", ks * 8, ", 32, false);\n");
      }
    }
    for (int mb = 0; mb < mbs; ++mb) {
      absl::StrAppend(
          &code,
          mb == 0 ? std::string("        {\n")
                  : absl::StrCat("        if (count > ", mb * 8, ") {\n"),
          "          ucl::wave_matrix<left, half, 8, 8> a;\n",
          "          ucl::WaveMatrixLoad(a, xs, ", mb * 8 * ch, " + b * 32 + ",
          ks * 8, ", ", ch, ");\n");
      for (int mi = 0; mi < nm; ++mi) {
        for (int nb = 0; nb < 4; ++nb) {
          absl::StrAppend(&code, "          ucl::WaveMatrixMAC(acc", mi, "_",
                          nb, "_", mb, ", a, w", mi, "_", nb, ");\n");
        }
      }
      absl::StrAppend(&code, "        }\n");
    }
    absl::StrAppend(&code, "      }\n");
  }
  absl::StrAppend(&code,
                  "      ucl::SyncThreads<WorkGroup, Local>();\n"
                  "    }\n"
                  "  }\n"
                  "  __local float* ost = (__local float*)wst;\n"
                  "  __local float4* ost4 = (__local float4*)wst;\n");
  return code;
}

// Apple M5 MPP MoE prefill kernel variant.
enum class MppMoeMode {
  // Default. `tile = 64` with pre-gathered contiguous activations
  // (`moe_gather_x` -> `x_grouped` and contiguous grouped `exp_hidden`, zero
  // `a_loc` TG staging, direct MPP `a_mat.slice`) and 128B/64B-coalesced
  // weight bursts staged through bank-conflict-free `raw_cache`.
  kCoal128,
  // `LRT_MOE_MPP_MODE=pipe128`: N=128 M=64 software-pipelined.
  kPipe128,
  // `LRT_MOE_MPP_MODE=n128` (or `LRT_MOE_MPP_N=128`): non-pipelined N=128 M=32.
  kN128,
};

// Selects the `MppMoeMode` from `LRT_MOE_MPP_MODE` / `LRT_MOE_MPP_N`.
MppMoeMode SelectMppMoeMode() {
  if (const char* mode = std::getenv("LRT_MOE_MPP_MODE");
      mode != nullptr && mode[0] != '\0') {
    const absl::string_view sv(mode);
    if (sv == "coal128") return MppMoeMode::kCoal128;
    if (sv == "pipe128") return MppMoeMode::kPipe128;
    if (sv == "n128" || sv == "128") return MppMoeMode::kN128;
  }
  const char* env_n = std::getenv("LRT_MOE_MPP_N");
  if (env_n != nullptr && absl::string_view(env_n) == "128") {
    return MppMoeMode::kN128;
  }
  return MppMoeMode::kCoal128;
}

int SelectMppMoeTile() {
  if (const char* env = std::getenv("LRT_MOE_MPP_TILE");
      env != nullptr && env[0] != '\0') {
    if (absl::string_view(env) == "32") return 32;
    if (absl::string_view(env) == "64") return 64;
  }
  const MppMoeMode mode = SelectMppMoeMode();
  return (mode == MppMoeMode::kCoal128 || mode == MppMoeMode::kPipe128) ? 64
                                                                        : 32;
}

bool UseMppMoeDbuf() {
  const char* env = std::getenv("LRT_MOE_MPP_DBUF");
  return env != nullptr && absl::string_view(env) == "1";
}

bool UseMppMoeF16Acc() {
  const char* env = std::getenv("LRT_MOE_MPP_F16_ACC");
  return env != nullptr && absl::string_view(env) == "1";
}

bool UseMppMoeBurst128() {
  const char* env = std::getenv("LRT_MOE_MPP_BURST128");
  return env != nullptr && absl::string_view(env) == "1";
}

bool UseMppMoePipeline() {
  if (const char* env = std::getenv("LRT_MOE_MPP_PIPE");
      env != nullptr && absl::string_view(env) == "0") {
    return false;
  }
  const MppMoeMode mode = SelectMppMoeMode();
  return mode == MppMoeMode::kPipe128;
}

// Emits the activation fetch of one 32-channel block `blk_expr` of an Apple
// M5 MPP MoE tile into `x0_cur` / `x1_cur` (plus `x2_cur` / `x3_cur` for the
// second 32-pair sub-tile when `tile64`), from `x` (`up`) or `hidden` (down).
std::string EmitMppMoeActivationFetch(bool up, bool tile64,
                                      absl::string_view blk_expr,
                                      absl::string_view indent) {
  std::string a;
  absl::StrAppend(&a, indent, "x0_cur = half4(0.0h); x1_cur = half4(0.0h);\n",
                  indent, "if (am < count) {\n", indent, "  int s0 = (",
                  blk_expr, ") * 8 + aq * 2;\n");
  if (up) {
    absl::StrAppend(&a, indent,
                    "  x0_cur = ucl::Convert<half4>(args.x.Read(at0, 0, "
                    "s0));\n",
                    indent,
                    "  x1_cur = ucl::Convert<half4>(args.x.Read(at0, 0, s0 + "
                    "1));\n");
  } else {
    absl::StrAppend(&a, indent,
                    "  x0_cur = ucl::Convert<half4>(args.hidden.Read(at0, "
                    "ak0, s0));\n",
                    indent,
                    "  x1_cur = ucl::Convert<half4>(args.hidden.Read(at0, "
                    "ak0, s0 + 1));\n");
  }
  absl::StrAppend(&a, indent, "}\n");
  if (tile64) {
    absl::StrAppend(&a, indent, "if (has_hi) {\n", indent,
                    "  x2_cur = half4(0.0h); x3_cur = half4(0.0h);\n", indent,
                    "  if (am + 32 < count) {\n", indent, "    int s0 = (",
                    blk_expr, ") * 8 + aq * 2;\n");
    if (up) {
      absl::StrAppend(&a, indent,
                      "    x2_cur = ucl::Convert<half4>(args.x.Read(at1, 0, "
                      "s0));\n",
                      indent,
                      "    x3_cur = ucl::Convert<half4>(args.x.Read(at1, 0, "
                      "s0 + 1));\n");
    } else {
      absl::StrAppend(
          &a, indent,
          "    x2_cur = ucl::Convert<half4>(args.hidden.Read(at1, "
          "ak1, s0));\n",
          indent,
          "    x3_cur = ucl::Convert<half4>(args.hidden.Read(at1, "
          "ak1, s0 + 1));\n");
    }
    absl::StrAppend(&a, indent, "  }\n", indent, "}\n");
  }
  return a;
}

// Emits the INT4 weight load of block `blk_expr` of row `rr` from `w` into
// `raw_cur`, plus the `float4` scale (`sv_cache`) and optional zero-point
// (`zpv_cache`) reloads for scale blocks of `sd * 32` weights (`sd` =
// `block_size / 32`), reloading only when `blk_expr` enters a new `float4`.
std::string EmitMppMoeWeightLoad(int blocks, absl::string_view blk_expr,
                                 bool first_blk, absl::string_view w,
                                 absl::string_view s, absl::string_view zp,
                                 int sd, absl::string_view ind) {
  std::string l;
  const bool pow2 = (sd == 1 || sd == 2 || sd == 4 || sd == 8);
  const int s_shift =
      (sd == 8) ? 3 : ((sd == 4) ? 2 : (sd == 2 ? 1 : 0));
  const bool aligned_s = pow2 && (blocks % (4 * sd) == 0);
  absl::StrAppend(&l, ind, "int bi_f = rr * args.w_stride + (", blk_expr,
                  ");\n", ind, "raw_cur = args.", w, ".Read(bi_f);\n");
  if (aligned_s) {
    const int s_stride4 = blocks / (4 * sd);
    const std::string s_read_idx =
        first_blk
            ? absl::StrCat("rr * ", s_stride4)
            : absl::StrCat("rr * ", s_stride4, " + ((", blk_expr, ") >> ",
                           s_shift + 2, ")");
    if (first_blk) {
      absl::StrAppend(&l, ind, "sv_cache = ucl::Convert<float4>(args.", s,
                      ".Read(", s_read_idx, "));\n");
      if (!zp.empty()) {
        absl::StrAppend(&l, ind, "zpv_cache = ucl::Convert<float4>(args.",
                        zp, ".Read(", s_read_idx, "));\n");
      }
    } else {
      const int reload_mask = 4 * sd - 1;
      absl::StrAppend(&l, ind, "if (((", blk_expr, ") & ", reload_mask,
                      ") == 0) {\n", ind,
                      "  sv_cache = ucl::Convert<float4>(args.", s,
                      ".Read(", s_read_idx, "));\n");
      if (!zp.empty()) {
        absl::StrAppend(&l, ind, "  zpv_cache = ucl::Convert<float4>(args.",
                        zp, ".Read(", s_read_idx, "));\n");
      }
      absl::StrAppend(&l, ind, "}\n");
    }
  } else {
    const std::string blk_div =
        ScaleBlockIndexExpr(absl::StrCat("(", blk_expr, ")"), sd);
    const std::string si_expr =
        sd == 1 ? "bi_f"
                : absl::StrCat("rr * ", blocks / sd, " + ", blk_div);
    if (!first_blk && pow2 && sd > 1) {
      absl::StrAppend(&l, ind, "if (((", blk_expr, ") & ", sd - 1,
                      ") == 0) {\n", ind, "  int si_f = ", si_expr, ";\n",
                      ind, "  sv_cache = ucl::Convert<float4>(args.", s,
                      ".Read(si_f >> 2));\n");
      if (!zp.empty()) {
        absl::StrAppend(&l, ind, "  zpv_cache = ucl::Convert<float4>(args.",
                        zp, ".Read(si_f >> 2));\n");
      }
      absl::StrAppend(&l, ind, "}\n");
    } else {
      absl::StrAppend(&l, ind, "int si_f = ", si_expr, ";\n", ind,
                      "sv_cache = ucl::Convert<float4>(args.", s,
                      ".Read(si_f >> 2));\n");
      if (!zp.empty()) {
        absl::StrAppend(&l, ind, "zpv_cache = ucl::Convert<float4>(args.",
                        zp, ".Read(si_f >> 2));\n");
      }
    }
  }
  return l;
}

// Emits the weight fetch of block `blk_expr` for the `gate` / `up` (`up`) or
// `down` matrix of an Apple M5 MPP MoE tile (see `EmitMppMoeWeightLoad`).
std::string EmitMppMoeWeightFetch(bool up, int blocks, int sd0, int sd1,
                                  bool has_gate_zp, bool has_up_zp,
                                  bool has_down_zp,
                                  absl::string_view blk_expr, bool first_blk,
                                  absl::string_view indent) {
  std::string out;
  const std::string inner = absl::StrCat(indent, "  ");
  if (up) {
    absl::StrAppend(
        &out, indent, "if (is_up == 0) {\n",
        EmitMppMoeWeightLoad(blocks, blk_expr, first_blk, "gate_w", "gate_s",
                             has_gate_zp ? "gate_zp" : "", sd0, inner),
        indent, "} else {\n",
        EmitMppMoeWeightLoad(blocks, blk_expr, first_blk, "up_w", "up_s",
                             has_up_zp ? "up_zp" : "", sd1, inner),
        indent, "}\n");
  } else {
    absl::StrAppend(
        &out, indent, "{\n",
        EmitMppMoeWeightLoad(blocks, blk_expr, first_blk, "down_w", "down_s",
                             has_down_zp ? "down_zp" : "", sd0, inner),
        indent, "}\n");
  }
  return out;
}

// Metal MetalPerformancePrimitives (`mpp::tensor_ops::matmul2d`, M5 neural
// accelerators) grouped INT4 expert projection for 32- or 64-pair tiles:
// 128-thread workgroups own 128 weight rows (`up`: 64 gate + 64 up rows, else
// 128 down rows) of one tile, with `transpose_right = true` vectorized `half4`
// weight staging, `relaxed_precision = true`, optional software-pipelined DRAM
// prefetch of `blk + 1` overlapping `matmul_op.run`, and optional M=64
// double-sub-tile weight reuse inside the same 16 KiB aliased TG buffer.
//
// `scale_div_0` / `scale_div_1` (`block_size / 32`, i.e. 1, 2 or 4) select the
// INT4 scale/zero-point block size of the first (`gate` or `down`) and second
// (`up`) matrix: 32-weight block `blk` reads scale `blk / scale_div`, reloading
// a `float4` scale vector once every `4 * scale_div` blocks when aligned.
std::string EmitMppMoeKernel(bool up, bool gelu, int blocks,
                             bool has_gate_zp = false, bool has_up_zp = false,
                             bool has_down_zp = false, int scale_div_0 = 1,
                             int scale_div_1 = 1, bool tile64 = false,
                             bool pipeline = false) {
  const bool has_any_zp = up ? (has_gate_zp || has_up_zp) : has_down_zp;
  const int sd0 = std::max(1, scale_div_0);
  const int sd1 = up ? std::max(1, scale_div_1) : sd0;
  std::string c =
      R"(#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
MAIN_FUNCTION($0) {
)";
  absl::StrAppend(&c, up ? "  args.out.SetBatchRef(0);\n"
                         : "  args.hidden.SetBatchRef(0);\n");
  absl::StrAppend(&c, R"(  int tid = ucl::GetLocalId<0>();
  int tile = ucl::GetGroupId<1>();
  int4 tinfo = args.tiles.Read(tile, 0, 0);
  int e = tinfo.x;
  int start = tinfo.y;
  int count = tinfo.z;
  if (count == 0) {
    return;
  }
  // 16 KiB shared storage: aliases K-loop staging (`a_loc0[32*32]` 2 KiB +
  // optional `a_loc1[32*32]` 2 KiB + `w_loc[128*32]` 8 KiB) with post-loop
  // FP32 accumulator `tmp[32*128]` (16 KiB), fitting 2 WGs per Apple Silicon
  // core (32 KiB limit).
  threadgroup float tmp[32 * 128] __attribute__((aligned(16)));
  threadgroup half* a_loc0 = (threadgroup half*)tmp;
)");
  if (tile64) {
    absl::StrAppend(&c, R"(  threadgroup half* a_loc1 = a_loc0 + 32 * 32;
  threadgroup half* w_loc = a_loc1 + 32 * 32;
  threadgroup half4* a_loc0_4 = (threadgroup half4*)a_loc0;
  threadgroup half4* a_loc1_4 = (threadgroup half4*)a_loc1;
)");
  } else {
    absl::StrAppend(&c, R"(  threadgroup half* w_loc = a_loc0 + 32 * 32;
  threadgroup half4* a_loc0_4 = (threadgroup half4*)a_loc0;
)");
  }
  absl::StrAppend(&c, R"(  threadgroup half4* w_loc4 = (threadgroup half4*)w_loc;
  threadgroup float4* tmp4 = (threadgroup float4*)tmp;
)");
  if (up) {
    absl::StrAppend(&c, R"(  int row_base = ucl::GetGroupId<0>() * 64;
  int is_up = tid >= 64 ? 1 : 0;
  int rr = e * args.n_rows + row_base + (tid % 64);
)");
  } else {
    absl::StrAppend(&c, R"(  int row_base = ucl::GetGroupId<0>() * 128;
  int rr = e * args.n_rows + row_base + tid;
)");
  }
  absl::StrAppend(&c, R"(  int am = tid >> 2;
  int aq = tid & 3;
  int at0 = 0;
  int ak0 = 0;
  if (am < count) {
    int4 ov = args.order.Read(start + am, 0, 0);
    at0 = ov.y;
    ak0 = ov.z;
  }
)");
  if (tile64) {
    absl::StrAppend(&c, R"(  const bool has_hi = count > 32;
  int at1 = 0;
  int ak1 = 0;
  if (am + 32 < count) {
    int4 ov = args.order.Read(start + 32 + am, 0, 0);
    at1 = ov.y;
    ak1 = ov.z;
  }
)");
  }
  absl::StrAppend(&c, R"(  threadgroup half4* w_dst4 = w_loc4 + (tid << 3);
  auto a_tile0 = tensor(a_loc0, dextents<int, 2>(32, 32));
)");
  if (tile64) {
    absl::StrAppend(&c,
                    "  auto a_tile1 = tensor(a_loc1, dextents<int, 2>(32, "
                    "32));\n");
  }
  absl::StrAppend(&c, R"(  auto b_tile = tensor(w_loc, dextents<int, 2>(32, 128));
  constexpr auto matmul_desc = mpp::tensor_ops::matmul2d_descriptor(32, 128, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<matmul_desc, execution_simdgroups<4>> matmul_op;
  auto c_tile0 = matmul_op.get_destination_cooperative_tensor<decltype(a_tile0), decltype(b_tile), float>();
  #pragma unroll_full
  for (uint16_t i = 0; i < c_tile0.get_capacity(); ++i) {
    if (c_tile0.is_valid_element(i)) c_tile0[i] = 0;
  }
)");
  if (tile64) {
    absl::StrAppend(&c, R"(  auto c_tile1 = matmul_op.get_destination_cooperative_tensor<decltype(a_tile1), decltype(b_tile), float>();
  if (has_hi) {
    #pragma unroll_full
    for (uint16_t i = 0; i < c_tile1.get_capacity(); ++i) {
      if (c_tile1.is_valid_element(i)) c_tile1[i] = 0;
    }
  }
)");
  }

  auto emit_a_fetch = [&](absl::string_view blk_expr,
                          absl::string_view indent) {
    return EmitMppMoeActivationFetch(up, tile64, blk_expr, indent);
  };

  auto emit_w_fetch = [&](absl::string_view blk_expr, bool first_blk,
                          absl::string_view indent) {
    return EmitMppMoeWeightFetch(up, blocks, sd0, sd1, has_gate_zp,
                                 has_up_zp, has_down_zp, blk_expr,
                                 first_blk, indent);
  };

  auto sci_expr_for = [&](int sd) -> std::string {
    const bool pow2 = (sd == 1 || sd == 2 || sd == 4 || sd == 8);
    const int s_shift =
        (sd == 8) ? 3 : ((sd == 4) ? 2 : (sd == 2 ? 1 : 0));
    if (pow2 && (blocks % (4 * sd) == 0)) {
      return s_shift == 0 ? "(blk & 3)"
                          : absl::StrCat("((blk >> ", s_shift, ") & 3)");
    }
    if (sd == 1) {
      return "((rr * args.w_stride + blk) & 3)";
    }
    return absl::StrCat("((rr * ", blocks / sd, " + ",
                        ScaleBlockIndexExpr("blk", sd), ") & 3)");
  };

  auto emit_unpack_cur = [&](absl::string_view indent) {
    std::string d;
    if (!up || sd0 == sd1) {
      absl::StrAppend(&d, indent, "int sci_d = ", sci_expr_for(sd0), ";\n");
    } else {
      absl::StrAppend(&d, indent, "int sci_d = (is_up == 0) ? ",
                      sci_expr_for(sd0), " : ", sci_expr_for(sd1), ";\n");
    }
    absl::StrAppend(&d, indent,
                    "float sc_d = (sci_d == 0) ? sv_cache.x : ((sci_d == 1) ? "
                    "sv_cache.y : ((sci_d == 2) ? sv_cache.z : sv_cache.w));\n",
                    indent, "half4 sch_d = half4(half(sc_d));\n");
    if (has_any_zp) {
      absl::StrAppend(
          &d, indent,
          "float zp_d = (sci_d == 0) ? zpv_cache.x : ((sci_d == 1) ? "
          "zpv_cache.y : ((sci_d == 2) ? zpv_cache.z : zpv_cache.w));\n",
          indent, "half4 bias_d = half4(half((-8.0f - zp_d) * sc_d));\n");
    } else {
      absl::StrAppend(&d, indent,
                      "half4 bias_d = half4(half(-8.0f * sc_d));\n");
    }
    static constexpr char kComps[] = {'x', 'y', 'z', 'w'};
    for (int ci = 0; ci < 4; ++ci) {
      const absl::string_view comp(&kComps[ci], 1);
      absl::StrAppend(
          &d, indent, "{\n", indent,
          "  half4 bh = half4(as_type<uchar4>(as_type<uint>(raw_cur.", comp,
          ") ^ 0x88888888u));\n", indent,
          "  half4 hi = floor(bh * 0.0625h);\n", indent,
          "  half4 lo = fma(hi, half4(-16.0h), bh);\n", indent,
          "  half4 w_ev = fma(lo, sch_d, bias_d);\n", indent,
          "  half4 w_od = fma(hi, sch_d, bias_d);\n", indent, "  w_dst4[",
          ci * 2 + 0, "] = half4(w_ev.x, w_od.x, w_ev.y, w_od.y);\n", indent,
          "  w_dst4[", ci * 2 + 1,
          "] = half4(w_ev.z, w_od.z, w_ev.w, w_od.w);\n", indent, "}\n");
    }
    return d;
  };

  absl::StrAppend(&c, "  float4 sv_cache = float4(0.0f);\n");
  if (has_any_zp) {
    absl::StrAppend(&c, "  float4 zpv_cache = float4(0.0f);\n");
  }
  absl::StrAppend(&c, "  int4 raw_cur;\n",
                  "  half4 x0_cur = half4(0.0h), x1_cur = half4(0.0h);\n");
  if (tile64) {
    absl::StrAppend(&c,
                    "  half4 x2_cur = half4(0.0h), x3_cur = half4(0.0h);\n");
  }
  if (pipeline) {
    // Software-pipelined prologue: prefetch `blk = 0` weights + activations.
    absl::StrAppend(&c, emit_w_fetch("0", /*first_blk=*/true, "  "),
                    emit_a_fetch("0", "  "));
  }
  absl::StrAppend(&c, "  for (int blk = 0; blk < ", blocks, "; ++blk) {\n");
  if (!pipeline) {
    absl::StrAppend(&c, emit_a_fetch("blk", "    "),
                    emit_w_fetch("blk", /*first_blk=*/false, "    "));
  }
  absl::StrAppend(&c, "    a_loc0_4[am * 8 + aq * 2] = x0_cur;\n",
                  "    a_loc0_4[am * 8 + aq * 2 + 1] = x1_cur;\n");
  if (tile64) {
    absl::StrAppend(&c, "    if (has_hi) {\n",
                    "      a_loc1_4[am * 8 + aq * 2] = x2_cur;\n",
                    "      a_loc1_4[am * 8 + aq * 2 + 1] = x3_cur;\n",
                    "    }\n");
  }
  absl::StrAppend(&c, emit_unpack_cur("    "),
                  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
  if (pipeline) {
    // Issue `blk + 1` DRAM loads BEFORE `matmul_op.run` so memory fetch
    // overlaps with neural-accelerator execution.
    absl::StrAppend(&c, "    if (blk + 1 < ", blocks, ") {\n",
                    "      int nb = blk + 1;\n",
                    emit_w_fetch("nb", /*first_blk=*/false, "      "),
                    emit_a_fetch("nb", "      "), "    }\n");
  }
  absl::StrAppend(&c, "    matmul_op.run(a_tile0, b_tile, c_tile0);\n");
  if (tile64) {
    absl::StrAppend(&c, "    if (has_hi) {\n",
                    "      matmul_op.run(a_tile1, b_tile, c_tile1);\n",
                    "    }\n");
  }
  absl::StrAppend(&c,
                  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                  "  }\n"
                  "  auto c_local = tensor(tmp, dextents<int, 2>(128, 32));\n");

  auto emit_epilogue_pass = [&](absl::string_view c_name, int m_offset,
                                absl::string_view indent) {
    std::string e;
    absl::StrAppend(&e, indent, c_name, ".store(c_local);\n", indent,
                    "threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    if (up) {
      absl::StrAppend(
          &e, indent, "for (int i = tid; i < 512; i += 128) {\n", indent,
          "  int m = i >> 4;\n", indent, "  int sl = i & 15;\n", indent,
          "  if (m + ", m_offset, " < count) {\n", indent,
          "    int4 ov = args.order.Read(start + ", m_offset,
          " + m, 0, 0);\n", indent, "    float4 gv = tmp4[m * 32 + sl];\n",
          indent, "    float4 uv = tmp4[m * 32 + sl + 16];\n",
          EmitGatedActivation(gelu, absl::StrCat(indent, "    ")), indent,
          "    float4 res = act * uv;\n", indent,
          "    { args.out::type lrt_wv = ucl::Convert<args.out::type>(res); "
          "args.out.Write(lrt_wv, ov.y, ov.z, row_base / 4 + sl); }\n",
          indent, "  }\n", indent, "}\n");
    } else {
      absl::StrAppend(
          &e, indent, "for (int i = tid; i < 1024; i += 128) {\n", indent,
          "  int m = i >> 5;\n", indent, "  int sl = i & 31;\n", indent,
          "  if (m + ", m_offset, " < count) {\n", indent,
          "    int4 ov = args.order.Read(start + ", m_offset,
          " + m, 0, 0);\n", indent, "    float4 res = tmp4[m * 32 + sl];\n",
          indent,
          "    { args.out::type lrt_wv = ucl::Convert<args.out::type>(res); "
          "args.out.Write(lrt_wv, ov.y, ov.z, row_base / 4 + sl); }\n",
          indent, "  }\n", indent, "}\n");
    }
    return e;
  };

  absl::StrAppend(&c, emit_epilogue_pass("c_tile0", 0, "  "));
  if (tile64) {
    absl::StrAppend(&c, "  if (has_hi) {\n",
                    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n",
                    emit_epilogue_pass("c_tile1", 32, "    "), "  }\n");
  }
  absl::StrAppend(&c, "}\n");
  return c;
}

// Emits one K-sub-block dequantize-and-MPP-matmul step for
// `EmitMppMoeKernelCoalesced`.
std::string EmitCoalescedMppUnpackAndRun(absl::string_view raw_expr,
                                         absl::string_view sc_expr,
                                         absl::string_view zp_expr,
                                         absl::string_view wd_base,
                                         absl::string_view b_name, int sub,
                                         bool has_any_zp, bool tile64,
                                         bool post_barrier) {
  static constexpr char kComps[] = {'x', 'y', 'z', 'w'};
  std::string s;
  absl::StrAppend(&s, "    {\n", "      int4 raw_cur = ", raw_expr, ";\n",
                  "      float sc_d = ", sc_expr, ";\n",
                  "      half4 sch_d = half4(half(sc_d));\n");
  if (has_any_zp) {
    absl::StrAppend(&s, "      half4 bias_d = half4(half((-8.0f - ", zp_expr,
                    ") * sc_d));\n");
  } else {
    absl::StrAppend(&s, "      half4 bias_d = half4(half(-8.0f * sc_d));\n");
  }
  absl::StrAppend(&s, "      threadgroup half4* w_dst4 = ", wd_base,
                  " + (tid << 3);\n");
  for (int ci = 0; ci < 4; ++ci) {
    const absl::string_view comp(&kComps[ci], 1);
    absl::StrAppend(
        &s, "      {\n",
        "        half4 bh = half4(as_type<uchar4>(as_type<uint>(raw_cur.", comp,
        ") ^ 0x88888888u));\n", "        half4 hi = floor(bh * 0.0625h);\n",
        "        half4 lo = fma(hi, half4(-16.0h), bh);\n",
        "        half4 w_ev = fma(lo, sch_d, bias_d);\n",
        "        half4 w_od = fma(hi, sch_d, bias_d);\n", "        w_dst4[",
        ci * 2 + 0, "] = half4(w_ev.x, w_od.x, w_ev.y, w_od.y);\n",
        "        w_dst4[", ci * 2 + 1,
        "] = half4(w_ev.z, w_od.z, w_ev.w, w_od.w);\n", "      }\n");
  }
  absl::StrAppend(&s,
                  "      threadgroup_barrier(mem_flags::mem_threadgroup);\n",
                  "      int k_off = (blk0 + ", sub, ") * 32;\n",
                  "      auto a_sl0 = a_mat.slice(k_off, start);\n",
                  "      matmul_op.run(a_sl0, ", b_name, ", c_tile0);\n");
  if (tile64) {
    absl::StrAppend(&s,
                    "      if (has_hi) {\n"
                    "        auto a_sl1 = a_mat.slice(k_off, start + 32);\n"
                    "        matmul_op.run(a_sl1, ",
                    b_name, ", c_tile1);\n", "      }\n");
  }
  if (post_barrier) {
    absl::StrAppend(&s,
                    "      threadgroup_barrier(mem_flags::mem_threadgroup);\n");
  }
  absl::StrAppend(&s, "    }\n");
  return s;
}

// Emits 8-block (`burst128`) scale and optional zero-point loads for
// `EmitMppMoeKernelCoalesced`, supporting block-32/64/128/256 (`sd` in
// {1, 2, 4, 8}).
std::string EmitCoalescedMppScales8(absl::string_view s_name,
                                    absl::string_view zp_name, int sd,
                                    absl::string_view ind) {
  std::string l;
  if (sd == 1) {
    absl::StrAppend(
        &l, ind, "int bi_s = (rr * args.w_stride + blk0) >> 2;\n", ind,
        "sv_lo = ucl::Convert<float4>(args.", s_name, ".Read(bi_s));\n", ind,
        "sv_hi = ucl::Convert<float4>(args.", s_name, ".Read(bi_s + 1));\n");
    if (!zp_name.empty()) {
      absl::StrAppend(&l, ind, "zpv_lo = ucl::Convert<float4>(args.", zp_name,
                      ".Read(bi_s));\n", ind,
                      "zpv_hi = ucl::Convert<float4>(args.", zp_name,
                      ".Read(bi_s + 1));\n");
    }
  } else if (sd == 2) {
    absl::StrAppend(&l, ind, "int bi_s = (rr * args.w_stride + blk0) >> 3;\n",
                    ind, "float4 sv_q = ucl::Convert<float4>(args.", s_name,
                    ".Read(bi_s));\n", ind,
                    "sv_lo = float4(sv_q.x, sv_q.x, sv_q.y, sv_q.y);\n", ind,
                    "sv_hi = float4(sv_q.z, sv_q.z, sv_q.w, sv_q.w);\n");
    if (!zp_name.empty()) {
      absl::StrAppend(&l, ind, "float4 zpv_q = ucl::Convert<float4>(args.",
                      zp_name, ".Read(bi_s));\n", ind,
                      "zpv_lo = float4(zpv_q.x, zpv_q.x, zpv_q.y, zpv_q.y);\n",
                      ind,
                      "zpv_hi = float4(zpv_q.z, zpv_q.z, zpv_q.w, zpv_q.w);\n");
    }
  } else if (sd == 4) {
    absl::StrAppend(&l, ind, "int si0 = (rr * args.w_stride + blk0) >> 2;\n",
                    ind, "float4 sv_q = ucl::Convert<float4>(args.", s_name,
                    ".Read(si0 >> 2));\n", ind,
                    "float s_lo = ((si0 & 2) == 0) ? sv_q.x : sv_q.z;\n", ind,
                    "float s_hi = ((si0 & 2) == 0) ? sv_q.y : sv_q.w;\n", ind,
                    "sv_lo = float4(s_lo);\n", ind, "sv_hi = float4(s_hi);\n");
    if (!zp_name.empty()) {
      absl::StrAppend(
          &l, ind, "float4 zpv_q = ucl::Convert<float4>(args.", zp_name,
          ".Read(si0 >> 2));\n", ind,
          "float z_lo = ((si0 & 2) == 0) ? zpv_q.x : zpv_q.z;\n", ind,
          "float z_hi = ((si0 & 2) == 0) ? zpv_q.y : zpv_q.w;\n", ind,
          "zpv_lo = float4(z_lo);\n", ind, "zpv_hi = float4(z_hi);\n");
    }
  } else {
    // sd == 8 (block-256): all 8 consecutive 32-weight blocks share 1 scale.
    absl::StrAppend(
        &l, ind, "int si0 = (rr * args.w_stride + blk0) >> 3;\n", ind,
        "float4 sv_q = ucl::Convert<float4>(args.", s_name,
        ".Read(si0 >> 2));\n", ind, "int sci = si0 & 3;\n", ind,
        "float s0 = (sci == 0) ? sv_q.x : ((sci == 1) ? sv_q.y : ((sci == "
        "2) ? sv_q.z : sv_q.w));\n",
        ind, "sv_lo = float4(s0);\n", ind, "sv_hi = float4(s0);\n");
    if (!zp_name.empty()) {
      absl::StrAppend(
          &l, ind, "float4 zpv_q = ucl::Convert<float4>(args.", zp_name,
          ".Read(si0 >> 2));\n", ind,
          "float z0 = (sci == 0) ? zpv_q.x : ((sci == 1) ? zpv_q.y : ((sci "
          "== 2) ? zpv_q.z : zpv_q.w));\n",
          ind, "zpv_lo = float4(z0);\n", ind, "zpv_hi = float4(z0);\n");
    }
  }
  return l;
}

// Emits 4-block scale and optional zero-point loads for
// `EmitMppMoeKernelCoalesced`, supporting block-32/64/128/256 (`sd` in
// {1, 2, 4, 8}).
std::string EmitCoalescedMppScales4(absl::string_view s_name,
                                    absl::string_view zp_name, int sd,
                                    absl::string_view ind) {
  std::string l;
  if (sd == 1) {
    absl::StrAppend(&l, ind, "int bi_s = (rr * args.w_stride + blk0) >> 2;\n",
                    ind, "sv_cache = ucl::Convert<float4>(args.", s_name,
                    ".Read(bi_s));\n");
    if (!zp_name.empty()) {
      absl::StrAppend(&l, ind, "zpv_cache = ucl::Convert<float4>(args.",
                      zp_name, ".Read(bi_s));\n");
    }
  } else if (sd == 2) {
    absl::StrAppend(&l, ind, "int si0 = (rr * args.w_stride + blk0) >> 1;\n",
                    ind, "float4 sv_q = ucl::Convert<float4>(args.", s_name,
                    ".Read(si0 >> 2));\n", ind,
                    "float s0 = ((si0 & 2) == 0) ? sv_q.x : sv_q.z;\n", ind,
                    "float s1 = ((si0 & 2) == 0) ? sv_q.y : sv_q.w;\n", ind,
                    "sv_cache = float4(s0, s0, s1, s1);\n");
    if (!zp_name.empty()) {
      absl::StrAppend(&l, ind, "float4 zpv_q = ucl::Convert<float4>(args.",
                      zp_name, ".Read(si0 >> 2));\n", ind,
                      "float z0 = ((si0 & 2) == 0) ? zpv_q.x : zpv_q.z;\n", ind,
                      "float z1 = ((si0 & 2) == 0) ? zpv_q.y : zpv_q.w;\n", ind,
                      "zpv_cache = float4(z0, z0, z1, z1);\n");
    }
  } else {
    const int shift = (sd == 8) ? 3 : 2;
    absl::StrAppend(
        &l, ind, "int si0 = (rr * args.w_stride + blk0) >> ", shift, ";\n", ind,
        "float4 sv_q = ucl::Convert<float4>(args.", s_name,
        ".Read(si0 >> 2));\n", ind, "int sci = si0 & 3;\n", ind,
        "float s0 = (sci == 0) ? sv_q.x : ((sci == 1) ? sv_q.y : ((sci == "
        "2) ? sv_q.z : sv_q.w));\n",
        ind, "sv_cache = float4(s0);\n");
    if (!zp_name.empty()) {
      absl::StrAppend(
          &l, ind, "float4 zpv_q = ucl::Convert<float4>(args.", zp_name,
          ".Read(si0 >> 2));\n", ind,
          "float z0 = (sci == 0) ? zpv_q.x : ((sci == 1) ? zpv_q.y : ((sci "
          "== 2) ? zpv_q.z : zpv_q.w));\n",
          ind, "zpv_cache = float4(z0);\n");
    }
  }
  return l;
}

// Emits the tile-store epilogue for one 32-row accumulator tile (`c_tile0` or
// `c_tile1`) in `EmitMppMoeKernelCoalesced`.
std::string EmitCoalescedMppEpiloguePass(absl::string_view c_name, int m_offset,
                                         bool up, bool gelu,
                                         absl::string_view indent) {
  std::string e;
  absl::StrAppend(&e, indent, c_name, ".store(c_local);\n", indent,
                  "threadgroup_barrier(mem_flags::mem_threadgroup);\n");
  if (up) {
    absl::StrAppend(
        &e, indent, "for (int i = tid; i < 512; i += 128) {\n", indent,
        "  int m = i >> 4;\n", indent, "  int sl = i & 15;\n", indent,
        "  if (m + ", m_offset, " < count) {\n", indent,
        "    float4 gv = float4(tmp4[m * 32 + sl]);\n", indent,
        "    float4 uv = float4(tmp4[m * 32 + sl + 16]);\n",
        EmitGatedActivation(gelu, absl::StrCat(indent, "    ")), indent,
        "    float4 res = act * uv;\n", indent, "    out4[(start + ", m_offset,
        " + m) * out_slices + (row_base >> 2) + sl] = half4(res);\n", indent,
        "  }\n", indent, "}\n");
  } else {
    absl::StrAppend(
        &e, indent, "for (int i = tid; i < 1024; i += 128) {\n", indent,
        "  int m = i >> 5;\n", indent, "  int sl = i & 31;\n", indent,
        "  if (m + ", m_offset, " < count) {\n", indent,
        "    int4 ov = args.order.Read(start + ", m_offset, " + m, 0, 0);\n",
        indent, "    float4 res = float4(tmp4[m * 32 + sl]);\n", indent,
        "    { args.out::type lrt_wv = ucl::Convert<args.out::type>(res); "
        "args.out.Write(lrt_wv, ov.y, ov.z, row_base / 4 + sl); }\n",
        indent, "  }\n", indent, "}\n");
  }
  return e;
}

// 128B/64B-coalesced, zero-`a_loc` Apple M5 MPP MoE kernel (`kCoal128`).
// Reads contiguous grouped FP16 activations directly via MPP `a_mat.slice`
// (zero `a_loc` TG staging, zero `order` lookups in K-loop), stages 8
// consecutive INT4 weight blocks (`burst128`, 128 B full cache-line bursts) or
// 4 blocks (64 B bursts) into bank-conflict-free `raw_cache` with zero-shuffle
// scale loads supporting block-32/64/128/256 (`scale_div_{0,1}` in {1,2,4,8}),
// and optionally double-buffers `w_loc` (`dbuf=true`, 24 KiB TG) or
// single-buffers `w_loc` (`dbuf=false`, 16 KiB TG, 2 WGs/core). For `up`,
// writes contiguous grouped FP16 `exp_hidden_grouped` directly so `down` also
// consumes `a_mat` with zero gather overhead.
std::string EmitMppMoeKernelCoalesced(bool up, bool gelu, int blocks, int k_dim,
                                      bool has_gate_zp, bool has_up_zp,
                                      bool has_down_zp, int scale_div_0,
                                      int scale_div_1, bool tile64, bool dbuf,
                                      bool f16_acc) {
  const bool has_any_zp = up ? (has_gate_zp || has_up_zp) : has_down_zp;
  const int sd0 = std::max(1, scale_div_0);
  const int sd1 = up ? std::max(1, scale_div_1) : sd0;
  const bool burst128 = !dbuf && (blocks % 8 == 0) && UseMppMoeBurst128();
  const std::string acc_t = f16_acc ? "half" : "float";
  const std::string tmp_t = f16_acc ? "half" : "float";
  const std::string tmp4_t = f16_acc ? "half4" : "float4";
  const int tg_uint4_count = dbuf ? 1536 : 1024;  // 24 KiB vs 16 KiB.
  std::string c =
      R"(#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
MAIN_FUNCTION($0) {
  int tid = ucl::GetLocalId<0>();
  int tile = ucl::GetGroupId<1>();
  int4 tinfo = args.tiles.Read(tile, 0, 0);
  int e = tinfo.x;
  int start = tinfo.y;
  int count = tinfo.z;
)";
  if (up) {
    absl::StrAppend(&c, R"(  int row_base = ucl::GetGroupId<0>() * 64;
  if (tile == 0) {
    device half4* out4_z = reinterpret_cast<device half4*>(args.out.GetHandle());
    int out_slices = args.n_rows >> 2;
    for (int i = tid; i < 64 * 16; i += 128) {
      int m = i >> 4;
      int sl = i & 15;
      out4_z[(args.num_pairs + m) * out_slices + (row_base >> 2) + sl] = half4(0.0h);
    }
  }
  if (count == 0) {
    return;
  }
  int is_up = tid >> 6;
  int ltid = tid & 63;
  int lane_b = ltid & )",
                    burst128 ? "7" : "3", R"(;
  int base_r = ltid >> )",
                    burst128 ? "3" : "2", R"(;
  int rr = e * args.n_rows + row_base + ltid;
)");
  } else {
    absl::StrAppend(&c, R"(  if (count == 0) {
    return;
  }
  int row_base = ucl::GetGroupId<0>() * 128;
  int lane_b = tid & )",
                    burst128 ? "7" : "3", R"(;
  int base_r = tid >> )",
                    burst128 ? "3" : "2", R"(;
  int rr = e * args.n_rows + row_base + tid;
)");
  }
  absl::StrAppend(
      &c, "  threadgroup uint4 tg_mem[", tg_uint4_count,
      "] __attribute__((aligned(16)));\n"
      "  threadgroup int4* raw_cache = (threadgroup int4*)tg_mem;\n");
  if (burst128) {
    absl::StrAppend(
        &c,
        "  threadgroup half* w_loc0 = (threadgroup half*)(tg_mem);\n"
        "  threadgroup half4* w_loc0_4 = (threadgroup half4*)w_loc0;\n"
        "  threadgroup half* w_loc1 = (threadgroup half*)(tg_mem + 512);\n"
        "  threadgroup half4* w_loc1_4 = (threadgroup half4*)w_loc1;\n");
  } else {
    absl::StrAppend(
        &c,
        "  threadgroup half* w_loc0 = (threadgroup half*)(tg_mem + 512);\n"
        "  threadgroup half4* w_loc0_4 = (threadgroup half4*)w_loc0;\n");
    if (dbuf) {
      absl::StrAppend(
          &c,
          "  threadgroup half* w_loc1 = (threadgroup half*)(tg_mem + 1024);\n"
          "  threadgroup half4* w_loc1_4 = (threadgroup half4*)w_loc1;\n");
    }
  }
  absl::StrAppend(
      &c, "  threadgroup ", tmp_t, "* tmp = (threadgroup ", tmp_t,
      "*)tg_mem;\n"
      "  threadgroup ",
      tmp4_t, "* tmp4 = (threadgroup ", tmp4_t, "*)tg_mem;\n",
      "  device half* A = const_cast<device half*>(reinterpret_cast<const "
      "device half*>(args.a_lin.GetHandle()));\n"
      "  auto a_mat = tensor(A, dextents<int, 2>(",
      k_dim,
      ", args.a_rows));\n"
      "  auto b_tile0 = tensor(w_loc0, dextents<int, 2>(32, 128));\n");
  if (dbuf || burst128) {
    absl::StrAppend(
        &c, "  auto b_tile1 = tensor(w_loc1, dextents<int, 2>(32, 128));\n");
  }
  absl::StrAppend(
      &c,
      "  constexpr auto matmul_desc = mpp::tensor_ops::matmul2d_descriptor("
      "32, 128, 32, false, true, true, "
      "mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n"
      "  mpp::tensor_ops::matmul2d<matmul_desc, execution_simdgroups<4>> "
      "matmul_op;\n"
      "  auto a_probe = a_mat.slice(0, start);\n"
      "  auto c_tile0 = "
      "matmul_op.get_destination_cooperative_tensor<decltype(a_probe), "
      "decltype(b_tile0), ",
      acc_t,
      ">();\n"
      "  #pragma unroll_full\n"
      "  for (uint16_t i = 0; i < c_tile0.get_capacity(); ++i) {\n"
      "    if (c_tile0.is_valid_element(i)) c_tile0[i] = 0;\n"
      "  }\n");
  if (tile64) {
    absl::StrAppend(
        &c,
        "  const bool has_hi = count > 32;\n"
        "  auto c_tile1 = "
        "matmul_op.get_destination_cooperative_tensor<decltype(a_probe), "
        "decltype(b_tile0), ",
        acc_t,
        ">();\n"
        "  if (has_hi) {\n"
        "    #pragma unroll_full\n"
        "    for (uint16_t i = 0; i < c_tile1.get_capacity(); ++i) {\n"
        "      if (c_tile1.is_valid_element(i)) c_tile1[i] = 0;\n"
        "    }\n"
        "  }\n");
  }
  static constexpr char kComps[] = {'x', 'y', 'z', 'w'};
  if (burst128) {
    absl::StrAppend(&c,
                    "  #pragma clang loop unroll(disable)\n"
                    "  for (int blk0 = 0; blk0 < ",
                    blocks, "; blk0 += 8) {\n", "    float4 sv_lo, sv_hi;\n");
    if (has_any_zp) {
      absl::StrAppend(
          &c, "    float4 zpv_lo = float4(0.0f), zpv_hi = float4(0.0f);\n");
    }
    if (up) {
      absl::StrAppend(
          &c, "    if (is_up == 0) {\n",
          EmitCoalescedMppScales8("gate_s", has_gate_zp ? "gate_zp" : "", sd0,
                                  "      "));
      for (int p = 0; p < 8; ++p) {
        absl::StrAppend(
            &c, "      raw_cache[lane_b * 128 + ", p * 8,
            " + base_r] = args.gate_w.Read((e * args.n_rows + row_base + ",
            p * 8, " + base_r) * args.w_stride + blk0 + lane_b);\n");
      }
      absl::StrAppend(&c, "    } else {\n",
                      EmitCoalescedMppScales8("up_s", has_up_zp ? "up_zp" : "",
                                              sd1, "      "));
      for (int p = 0; p < 8; ++p) {
        absl::StrAppend(
            &c, "      raw_cache[lane_b * 128 + 64 + ", p * 8,
            " + base_r] = args.up_w.Read((e * args.n_rows + row_base + ", p * 8,
            " + base_r) * args.w_stride + blk0 + lane_b);\n");
      }
      absl::StrAppend(&c, "    }\n");
    } else {
      absl::StrAppend(
          &c, EmitCoalescedMppScales8("down_s", has_down_zp ? "down_zp" : "",
                                      sd0, "    "));
      for (int p = 0; p < 8; ++p) {
        absl::StrAppend(
            &c, "    raw_cache[lane_b * 128 + ", p * 16,
            " + base_r] = args.down_w.Read((e * args.n_rows + row_base + ",
            p * 16, " + base_r) * args.w_stride + blk0 + lane_b);\n");
      }
    }
    absl::StrAppend(&c,
                    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                    "    int4 r4 = raw_cache[4 * 128 + tid];\n"
                    "    int4 r5 = raw_cache[5 * 128 + tid];\n"
                    "    int4 r6 = raw_cache[6 * 128 + tid];\n"
                    "    int4 r7 = raw_cache[7 * 128 + tid];\n"
                    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    for (int sub = 0; sub < 4; ++sub) {
      const absl::string_view sc_c(&kComps[sub], 1);
      absl::StrAppend(
          &c, EmitCoalescedMppUnpackAndRun(
                  absl::StrCat("raw_cache[", sub * 128, " + tid]"),
                  absl::StrCat("sv_lo.", sc_c), absl::StrCat("zpv_lo.", sc_c),
                  "w_loc1_4", "b_tile1", sub, has_any_zp, tile64,
                  /*post_barrier=*/sub < 3));
    }
    for (int sub = 4; sub < 8; ++sub) {
      const absl::string_view sc_c(&kComps[sub - 4], 1);
      const bool use_b0 = (sub & 1) == 0;
      absl::StrAppend(
          &c,
          EmitCoalescedMppUnpackAndRun(
              absl::StrCat("r", sub), absl::StrCat("sv_hi.", sc_c),
              absl::StrCat("zpv_hi.", sc_c), use_b0 ? "w_loc0_4" : "w_loc1_4",
              use_b0 ? "b_tile0" : "b_tile1", sub, has_any_zp, tile64,
              /*post_barrier=*/sub == 7));
    }
    absl::StrAppend(&c, "  }\n");
  } else {
    absl::StrAppend(&c,
                    "  #pragma clang loop unroll(disable)\n"
                    "  for (int blk0 = 0; blk0 < ",
                    blocks, "; blk0 += 4) {\n", "    float4 sv_cache;\n");
    if (has_any_zp) {
      absl::StrAppend(&c, "    float4 zpv_cache = float4(0.0f);\n");
    }
    if (up) {
      absl::StrAppend(
          &c, "    if (is_up == 0) {\n",
          EmitCoalescedMppScales4("gate_s", has_gate_zp ? "gate_zp" : "", sd0,
                                  "      "));
      for (int p = 0; p < 4; ++p) {
        absl::StrAppend(
            &c, "      raw_cache[lane_b * 128 + ", p * 16,
            " + base_r] = args.gate_w.Read((e * args.n_rows + row_base + ",
            p * 16, " + base_r) * args.w_stride + blk0 + lane_b);\n");
      }
      absl::StrAppend(&c, "    } else {\n",
                      EmitCoalescedMppScales4("up_s", has_up_zp ? "up_zp" : "",
                                              sd1, "      "));
      for (int p = 0; p < 4; ++p) {
        absl::StrAppend(
            &c, "      raw_cache[lane_b * 128 + 64 + ", p * 16,
            " + base_r] = args.up_w.Read((e * args.n_rows + row_base + ",
            p * 16, " + base_r) * args.w_stride + blk0 + lane_b);\n");
      }
      absl::StrAppend(&c, "    }\n");
    } else {
      absl::StrAppend(
          &c, EmitCoalescedMppScales4("down_s", has_down_zp ? "down_zp" : "",
                                      sd0, "    "));
      for (int p = 0; p < 4; ++p) {
        absl::StrAppend(
            &c, "    raw_cache[lane_b * 128 + ", p * 32,
            " + base_r] = args.down_w.Read((e * args.n_rows + row_base + ",
            p * 32, " + base_r) * args.w_stride + blk0 + lane_b);\n");
      }
    }
    absl::StrAppend(&c,
                    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    for (int sub = 0; sub < 4; ++sub) {
      const absl::string_view sc_c(&kComps[sub], 1);
      const bool use_buf1 = dbuf && ((sub & 1) == 1);
      absl::StrAppend(&c, EmitCoalescedMppUnpackAndRun(
                              absl::StrCat("raw_cache[", sub * 128, " + tid]"),
                              absl::StrCat("sv_cache.", sc_c),
                              absl::StrCat("zpv_cache.", sc_c),
                              use_buf1 ? "w_loc1_4" : "w_loc0_4",
                              use_buf1 ? "b_tile1" : "b_tile0", sub, has_any_zp,
                              tile64, /*post_barrier=*/!dbuf));
    }
    absl::StrAppend(&c, "  }\n");
    if (dbuf) {
      absl::StrAppend(&c,
                      "  threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    }
  }
  absl::StrAppend(&c,
                  "  auto c_local = tensor(tmp, dextents<int, 2>(128, 32));\n");
  if (up) {
    absl::StrAppend(&c,
                    "  device half4* out4 = reinterpret_cast<device "
                    "half4*>(args.out.GetHandle());\n"
                    "  int out_slices = args.n_rows >> 2;\n");
  }
  absl::StrAppend(&c,
                  EmitCoalescedMppEpiloguePass("c_tile0", 0, up, gelu, "  "));
  if (tile64) {
    absl::StrAppend(
        &c, "  if (has_hi) {\n",
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n",
        EmitCoalescedMppEpiloguePass("c_tile1", 32, up, gelu, "    "), "  }\n");
  }
  absl::StrAppend(&c, "}\n");
  return c;
}

// Returns the Metal `moe_group_tokens` kernel: a parallel threadgroup atomic
// histogram of the (token, slot) pairs per expert, a two-level 8 x 32-lane
// `simd_prefix_exclusive_sum` over experts into pair and tile offsets, and a
// parallel atomic scatter into `order`. Requires `num_experts <= 256` and
// exact 32-lane SIMD groups.
std::string GenerateMetalMoeGroupTokensCode(int tile) {
  return absl::StrCat(
      "MAIN_FUNCTION($0) {\n"
      "  int tid = ucl::GetLocalId<0>();\n"
      "  args.sel_idx.SetBatchRef(0);\n"
      "  threadgroup atomic_uint cnt[256];\n"
      "  threadgroup atomic_uint cur[256];\n"
      "  threadgroup uint sg_p[8];\n"
      "  threadgroup uint sg_t[8];\n"
      "  threadgroup uint total_tiles_tg;\n"
      "  atomic_store_explicit(&cnt[tid], 0u, memory_order_relaxed);\n"
      "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      "  for (int q = tid; q < args.num_q; q += 256) {\n"
      "    int t = q / args.k_slices;\n"
      "    int ks = q % args.k_slices;\n"
      "    int4 v = args.sel_idx.Read(t, 0, ks);\n"
      "    int k0 = ks * 4;\n"
      "    if (v.x >= 0 && v.x < args.num_experts) {\n"
      "      atomic_fetch_add_explicit(&cnt[v.x], 1u, "
      "memory_order_relaxed);\n"
      "    }\n"
      "    if (k0 + 1 < args.top_k && v.y >= 0 && v.y < args.num_experts) {\n"
      "      atomic_fetch_add_explicit(&cnt[v.y], 1u, "
      "memory_order_relaxed);\n"
      "    }\n"
      "    if (k0 + 2 < args.top_k && v.z >= 0 && v.z < args.num_experts) {\n"
      "      atomic_fetch_add_explicit(&cnt[v.z], 1u, "
      "memory_order_relaxed);\n"
      "    }\n"
      "    if (k0 + 3 < args.top_k && v.w >= 0 && v.w < args.num_experts) {\n"
      "      atomic_fetch_add_explicit(&cnt[v.w], 1u, "
      "memory_order_relaxed);\n"
      "    }\n"
      "  }\n"
      "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      "  uint my_cnt = (tid < args.num_experts) ? "
      "atomic_load_explicit(&cnt[tid], memory_order_relaxed) : 0u;\n"
      "  uint my_nt = (my_cnt + ",
      tile - 1, "u) / ", tile,
      "u;\n"
      "  uint p_in = simd_prefix_exclusive_sum(my_cnt);\n"
      "  uint t_in = simd_prefix_exclusive_sum(my_nt);\n"
      "  uint sg = uint(tid) >> 5;\n"
      "  uint lane = uint(tid) & 31u;\n"
      "  if (lane == 31u) {\n"
      "    sg_p[sg] = p_in + my_cnt;\n"
      "    sg_t[sg] = t_in + my_nt;\n"
      "  }\n"
      "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      "  if (sg == 0u) {\n"
      "    uint sp = (lane < 8u) ? sg_p[lane] : 0u;\n"
      "    uint st = (lane < 8u) ? sg_t[lane] : 0u;\n"
      "    uint sp_pref = simd_prefix_exclusive_sum(sp);\n"
      "    uint st_pref = simd_prefix_exclusive_sum(st);\n"
      "    if (lane < 8u) {\n"
      "      sg_p[lane] = sp_pref;\n"
      "      sg_t[lane] = st_pref;\n"
      "    }\n"
      "    if (lane == 7u) {\n"
      "      total_tiles_tg = st_pref + st;\n"
      "    }\n"
      "  }\n"
      "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      "  uint my_poff = sg_p[sg] + p_in;\n"
      "  uint my_toff = sg_t[sg] + t_in;\n"
      "  atomic_store_explicit(&cur[tid], my_poff, memory_order_relaxed);\n"
      "  if (tid < args.num_experts) {\n"
      "    int pos0 = int(my_poff);\n"
      "    int toff0 = int(my_toff);\n"
      "    int cnt0 = int(my_cnt);\n"
      "    int nt0 = int(my_nt);\n"
      "    for (int i = 0; i < nt0; ++i) {\n"
      "      int4 tv = ucl::Init<int4>(tid, pos0 + i * ",
      tile, ", min(", tile, ", cnt0 - i * ", tile,
      "), 0);\n"
      "      { args.tiles::type lrt_wv = ucl::Convert<args.tiles::type>(tv); "
      "args.tiles.Write(lrt_wv, toff0 + i, 0, 0); }\n"
      "    }\n"
      "  }\n"
      "  for (int j = int(total_tiles_tg) + tid; j < args.max_tiles; j += "
      "256) {\n"
      "    int4 zv = ucl::Init<int4>(0, 0, 0, 0);\n"
      "    { args.tiles::type lrt_zv = ucl::Convert<args.tiles::type>(zv); "
      "args.tiles.Write(lrt_zv, j, 0, 0); }\n"
      "  }\n"
      "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      "  for (int q = tid; q < args.num_q; q += 256) {\n"
      "    int t = q / args.k_slices;\n"
      "    int ks = q % args.k_slices;\n"
      "    int4 v = args.sel_idx.Read(t, 0, ks);\n"
      "    int k0 = ks * 4;\n"
      "    int ids[4] = {v.x, v.y, v.z, v.w};\n"
      "    for (int c = 0; c < 4; ++c) {\n"
      "      int k_slot = k0 + c;\n"
      "      if (k_slot < args.top_k) {\n"
      "        int e = ids[c];\n"
      "        if (e >= 0 && e < args.num_experts) {\n"
      "          uint pos = atomic_fetch_add_explicit(&cur[e], 1u, "
      "memory_order_relaxed);\n"
      "          int pid = q * 4 + c;\n"
      "          int4 ov = ucl::Init<int4>(pid, t, k_slot, 0);\n"
      "          { args.order::type lrt_ov = "
      "ucl::Convert<args.order::type>(ov); args.order.Write(lrt_ov, "
      "int(pos), 0, 0); }\n"
      "        }\n"
      "      }\n"
      "    }\n"
      "  }\n"
      "}\n");
}

// Returns the OpenCL `moe_group_tokens` kernel: a parallel `__local` atomic
// histogram of `(token, slot)` pairs per expert, an 8-step parallel Blelloch
// exclusive prefix sum over experts into pair and tile offsets, and a parallel
// atomic scatter into `order`. Requires `num_experts <= 256`.
std::string GenerateOpenClMoeGroupTokensCode(int tile) {
  return absl::StrCat(
      "__attribute__((reqd_work_group_size(256, 1, 1)))\n"
      "MAIN_FUNCTION($0) {\n"
      "  int tid = ucl::GetLocalId<0>();\n"
      "  args.sel_idx.SetBatchRef(0);\n"
      "  __local uint cnt[256];\n"
      "  __local uint cur[256];\n"
      "  __local uint poff[256];\n"
      "  __local uint toff[257];\n"
      "  cnt[tid] = 0u;\n"
      "  ucl::SyncThreads<WorkGroup, Local>();\n"
      "  for (int q = tid; q < args.num_q; q += 256) {\n"
      "    int t = q / args.k_slices;\n"
      "    int ks = q % args.k_slices;\n"
      "    int4 v = args.sel_idx.Read(t, 0, ks);\n"
      "    int k0 = ks * 4;\n"
      "    if (v.x >= 0 && v.x < args.num_experts) {\n"
      "      atomic_inc(&cnt[v.x]);\n"
      "    }\n"
      "    if (k0 + 1 < args.top_k && v.y >= 0 && v.y < args.num_experts) {\n"
      "      atomic_inc(&cnt[v.y]);\n"
      "    }\n"
      "    if (k0 + 2 < args.top_k && v.z >= 0 && v.z < args.num_experts) {\n"
      "      atomic_inc(&cnt[v.z]);\n"
      "    }\n"
      "    if (k0 + 3 < args.top_k && v.w >= 0 && v.w < args.num_experts) {\n"
      "      atomic_inc(&cnt[v.w]);\n"
      "    }\n"
      "  }\n"
      "  ucl::SyncThreads<WorkGroup, Local>();\n"
      "  uint my_cnt = (tid < args.num_experts) ? cnt[tid] : 0u;\n"
      "  uint my_nt = (my_cnt + ",
      tile - 1, "u) / ", tile,
      "u;\n"
      "  poff[tid] = my_cnt;\n"
      "  toff[tid] = my_nt;\n"
      "  ucl::SyncThreads<WorkGroup, Local>();\n"
      "  for (int offset = 1; offset < 256; offset <<= 1) {\n"
      "    int idx = ((tid + 1) * (offset << 1)) - 1;\n"
      "    if (idx < 256) {\n"
      "      poff[idx] += poff[idx - offset];\n"
      "      toff[idx] += toff[idx - offset];\n"
      "    }\n"
      "    ucl::SyncThreads<WorkGroup, Local>();\n"
      "  }\n"
      "  if (tid == 0) {\n"
      "    toff[256] = toff[255];\n"
      "    poff[255] = 0u;\n"
      "    toff[255] = 0u;\n"
      "  }\n"
      "  ucl::SyncThreads<WorkGroup, Local>();\n"
      "  for (int offset = 128; offset >= 1; offset >>= 1) {\n"
      "    int idx = ((tid + 1) * (offset << 1)) - 1;\n"
      "    if (idx < 256) {\n"
      "      uint tp = poff[idx - offset];\n"
      "      poff[idx - offset] = poff[idx];\n"
      "      poff[idx] += tp;\n"
      "      uint tt = toff[idx - offset];\n"
      "      toff[idx - offset] = toff[idx];\n"
      "      toff[idx] += tt;\n"
      "    }\n"
      "    ucl::SyncThreads<WorkGroup, Local>();\n"
      "  }\n"
      "  uint my_poff = poff[tid];\n"
      "  uint my_toff = toff[tid];\n"
      "  cur[tid] = my_poff;\n"
      "  if (tid < args.num_experts) {\n"
      "    int pos0 = (int)(my_poff);\n"
      "    int toff0 = (int)(my_toff);\n"
      "    int cnt0 = (int)(my_cnt);\n"
      "    int nt0 = (int)(my_nt);\n"
      "    for (int i = 0; i < nt0; ++i) {\n"
      "      int4 tv = ucl::Init<int4>(tid, pos0 + i * ",
      tile, ", min(", tile, ", cnt0 - i * ", tile,
      "), 0);\n"
      "      { args.tiles::type lrt_wv = ucl::Convert<args.tiles::type>(tv); "
      "args.tiles.Write(lrt_wv, toff0 + i, 0, 0); }\n"
      "    }\n"
      "  }\n"
      "  for (int j = (int)(toff[256]) + tid; j < args.max_tiles; j += 256) {\n"
      "    int4 zv = ucl::Init<int4>(0, 0, 0, 0);\n"
      "    { args.tiles::type lrt_zv = ucl::Convert<args.tiles::type>(zv); "
      "args.tiles.Write(lrt_zv, j, 0, 0); }\n"
      "  }\n"
      "  ucl::SyncThreads<WorkGroup, Local>();\n"
      "  for (int q = tid; q < args.num_q; q += 256) {\n"
      "    int t = q / args.k_slices;\n"
      "    int ks = q % args.k_slices;\n"
      "    int4 v = args.sel_idx.Read(t, 0, ks);\n"
      "    int k0 = ks * 4;\n"
      "    int ids[4] = {v.x, v.y, v.z, v.w};\n"
      "    for (int c = 0; c < 4; ++c) {\n"
      "      int k_slot = k0 + c;\n"
      "      if (k_slot < args.top_k) {\n"
      "        int e = ids[c];\n"
      "        if (e >= 0 && e < args.num_experts) {\n"
      "          uint pos = atomic_inc(&cur[e]);\n"
      "          int pid = q * 4 + c;\n"
      "          int4 ov = ucl::Init<int4>(pid, t, k_slot, 0);\n"
      "          { args.order::type lrt_ov = "
      "ucl::Convert<args.order::type>(ov); args.order.Write(lrt_ov, "
      "(int)(pos), 0, 0); }\n"
      "        }\n"
      "      }\n"
      "    }\n"
      "  }\n"
      "}\n");
}

// Adds `moe_group_tokens`: one workgroup buckets the (token, slot) pairs of
// `sel_idx` by expert into `order` (`[pair id, token, slot, 0]`) and emits
// `tiles` (`[expert, start, count, 0]`) of up to `tile` pairs of one expert,
// zero-filled up to `max_tiles`. On Metal and OpenCL, uses a parallel
// workgroup atomic histogram + prefix sum + parallel atomic scatter (256x less
// per-thread work than the serial two-pass scan).
void AddMoeGroupTokensOp(MlDriftBuildContext& ctx,
                         const MlDriftTensorHandle& sel_idx,
                         const MlDriftTensorHandle& order,
                         const MlDriftTensorHandle& tiles, int seq_len,
                         int top_k, int num_experts, int tile, int max_tiles) {
  const ml_drift::GpuInfo& gpu_info = ctx.gpu_model_builder->gpu_info();
  const int k_slices = (top_k + 3) / 4;
  const int k_padded4 = k_slices * 4;
  auto sort_op = std::make_unique<FixedWorkgroupOp>(ml_drift::int3(256, 1, 1),
                                                    ml_drift::int3(256, 1, 1));
  sort_op->AddSrcTensor("sel_idx", sel_idx.tensor_desc);
  sort_op->AddDstTensor("order", order.tensor_desc);
  sort_op->AddDstTensor("tiles", tiles.tensor_desc);
  sort_op->args_.AddInt("num_q", seq_len * k_slices);
  sort_op->args_.AddInt("k_slices", k_slices);
  sort_op->args_.AddInt("k_padded4", k_padded4);
  sort_op->args_.AddInt("top_k", top_k);
  sort_op->args_.AddInt("num_experts", num_experts);
  sort_op->args_.AddInt("max_tiles", max_tiles);
  // The parallel histogram / prefix-sum path calls `simd_prefix_exclusive_sum`
  // and hardcodes 8 x 32-lane SIMD groups (`sg = tid >> 5`, `sg_p[8]`), so it
  // requires exact 32-lane Apple SIMD groups (MSL 2.2+).
  if (gpu_info.IsApiMetal() && SupportsExactWave32Shuffle(gpu_info) &&
      num_experts <= 256) {
    sort_op->code_ = GenerateMetalMoeGroupTokensCode(tile);
    ctx.gpu_model_builder->AddGpuOperation(
        {sel_idx}, {order, tiles}, std::move(sort_op), "moe_group_tokens");
    return;
  }
  if (gpu_info.IsApiOpenCl() && num_experts <= 256 &&
      BoolFromEnv("LRT_MOE_GROUP_ATOMIC").value_or(true)) {
    sort_op->code_ = GenerateOpenClMoeGroupTokensCode(tile);
    ctx.gpu_model_builder->AddGpuOperation(
        {sel_idx}, {order, tiles}, std::move(sort_op), "moe_group_tokens");
    return;
  }
  std::string code;
  if (gpu_info.IsApiOpenCl()) {
    code = "__attribute__((reqd_work_group_size(256, 1, 1)))\n";
  }
  // The staging pass is shared by the counting and the scattering sweeps.
  const std::string stage =
      "    int q = base + tid;\n"
      "    int4 v = ucl::Init<int4>(-1, -1, -1, -1);\n"
      "    if (q < args.num_q) {\n"
      "      int t = q / args.k_slices;\n"
      "      int ks = q % args.k_slices;\n"
      "      v = args.sel_idx.Read(t, 0, ks);\n"
      "      int k0 = ks * 4;\n"
      "      if (k0 + 1 >= args.top_k) {\n"
      "        v.y = -1;\n"
      "      }\n"
      "      if (k0 + 2 >= args.top_k) {\n"
      "        v.z = -1;\n"
      "      }\n"
      "      if (k0 + 3 >= args.top_k) {\n"
      "        v.w = -1;\n"
      "      }\n"
      "    }\n"
      "    stage[tid] = v;\n"
      "    ucl::SyncThreads<WorkGroup, Local>();\n";
  absl::StrAppend(
      &code,
      "MAIN_FUNCTION($0) {\n"
      "  int tid = ucl::GetLocalId<0>();\n"
      "  args.sel_idx.SetBatchRef(0);\n"
      "  __local int4 stage[256];\n"
      "  __local int cnt[256];\n"
      "  __local int poff[256];\n"
      "  __local int toff[257];\n"
      "  int my_cnt = 0;\n"
      "  for (int base = 0; base < args.num_q; base += 256) {\n",
      stage,
      "    if (tid < args.num_experts) {\n"
      "      for (int j = 0; j < 256; ++j) {\n"
      "        int4 sv = stage[j];\n"
      "        if (sv.x == tid) {\n"
      "          my_cnt += 1;\n"
      "        }\n"
      "        if (sv.y == tid) {\n"
      "          my_cnt += 1;\n"
      "        }\n"
      "        if (sv.z == tid) {\n"
      "          my_cnt += 1;\n"
      "        }\n"
      "        if (sv.w == tid) {\n"
      "          my_cnt += 1;\n"
      "        }\n"
      "      }\n"
      "    }\n"
      "    ucl::SyncThreads<WorkGroup, Local>();\n"
      "  }\n"
      "  cnt[tid] = my_cnt;\n"
      "  ucl::SyncThreads<WorkGroup, Local>();\n"
      "  if (tid == 0) {\n"
      "    int acc_p = 0;\n"
      "    int acc_t = 0;\n"
      "    for (int e = 0; e < args.num_experts; ++e) {\n"
      "      poff[e] = acc_p;\n"
      "      toff[e] = acc_t;\n"
      "      acc_p += cnt[e];\n"
      "      acc_t += (cnt[e] + ",
      tile - 1, ") / ", tile,
      ";\n"
      "    }\n"
      "    toff[args.num_experts] = acc_t;\n"
      "  }\n"
      "  ucl::SyncThreads<WorkGroup, Local>();\n"
      "  int pos = 0;\n"
      "  if (tid < args.num_experts) {\n"
      "    pos = poff[tid];\n"
      "    int nt = (my_cnt + ",
      tile - 1, ") / ", tile,
      ";\n"
      "    for (int i = 0; i < nt; ++i) {\n"
      "      int4 tv = ucl::Init<int4>(tid, pos + i * ",
      tile, ", min(", tile, ", my_cnt - i * ", tile,
      "), 0);\n"
      "      { args.tiles::type lrt_wv = ucl::Convert<args.tiles::type>(tv); "
      "args.tiles.Write(lrt_wv, toff[tid] + i, 0, 0); }\n"
      "    }\n"
      "  }\n"
      "  for (int j = toff[args.num_experts] + tid; j < args.max_tiles; j += "
      "256) {\n"
      "    int4 zv = ucl::Init<int4>(0, 0, 0, 0);\n"
      "    { args.tiles::type lrt_zv = ucl::Convert<args.tiles::type>(zv); "
      "args.tiles.Write(lrt_zv, j, 0, 0); }\n"
      "  }\n"
      "  for (int base = 0; base < args.num_q; base += 256) {\n",
      stage,
      "    if (tid < args.num_experts) {\n"
      "      for (int j = 0; j < 256; ++j) {\n"
      "        int4 sv = stage[j];\n"
      "        if (sv.x == tid || sv.y == tid || sv.z == tid || sv.w == tid) "
      "{\n"
      "          int ids[4];\n"
      "          ids[0] = sv.x;\n"
      "          ids[1] = sv.y;\n"
      "          ids[2] = sv.z;\n"
      "          ids[3] = sv.w;\n"
      "          for (int c = 0; c < 4; ++c) {\n"
      "            if (ids[c] == tid) {\n"
      "              int pid = (base + j) * 4 + c;\n"
      "              int4 ov = ucl::Init<int4>(pid, pid / args.k_padded4, "
      "pid "
      "% args.k_padded4, 0);\n"
      "              { args.order::type lrt_ov = "
      "ucl::Convert<args.order::type>(ov); args.order.Write(lrt_ov, pos, 0, "
      "0); }\n"
      "              pos += 1;\n"
      "            }\n"
      "          }\n"
      "        }\n"
      "      }\n"
      "    }\n"
      "    ucl::SyncThreads<WorkGroup, Local>();\n"
      "  }\n"
      "}\n");
  sort_op->code_ = std::move(code);
  ctx.gpu_model_builder->AddGpuOperation(
      {sel_idx}, {order, tiles}, std::move(sort_op), "moe_group_tokens");
}

// Kernel choice and tiling of the token-grouped expert projections.
struct GroupedMoeConfig {
  GroupedMoeKernels kernels;
  // Upper bound of tiles of `kernels.tile` pairs.
  int max_tiles = 0;
  // True when symmetric `kInt4Block32` grouped projections use the 128-thread
  // coalesced K-major tiled shared-memory kernel (`tile = 32`, `N_TILE = 64`
  // gate+up / `128` down) instead of the 64-thread uncoalesced scalar kernel.
  bool tiled_int4 = false;
  // True when symmetric `kInt8PerChannel` or `kInt8Block32` grouped
  // projections use the 64-thread `tile = 8`, `chunk <= 256` INT8 kernel
  // (8 tokens/thread on both `up` and `down`, hoisted per-channel scales,
  // 1-op `uchar4` unpack, `<= 12.1 KiB` local memory) instead of
  // `EmitScalarGroupedBody` or the ungrouped decode loop.
  bool tiled_int8 = false;
};

bool UseTiledGroupedMoeInt4(const ml_drift::GpuInfo& gpu_info,
                            const GroupedMoeKernels& kernels,
                            const MoeConstantWeightHandles& gate_exps,
                            const MoeConstantWeightHandles& up_exps,
                            const MoeConstantWeightHandles& down_exps,
                            int hidden_size, int moe_inter) {
  if (kernels.mpp || kernels.wave_up || kernels.wave_down) return false;
  if (!gpu_info.IsApiOpenCl() && !gpu_info.IsApiMetal() &&
      !gpu_info.IsApiWebGpu()) {
    return false;
  }
  // `EmitCoalescedTiledGroupedMoeInt4Code` allocates ~25.25 KiB of `__local`
  // memory, above the 16 KiB WebGPU spec minimum unless reported larger.
  constexpr int64_t kTiledGroupedMoeLocalBytes = 26 * 1024;
  if (gpu_info.IsApiWebGpu() &&
      gpu_info.webgpu_info.max_compute_workgroup_storage_size <
          kTiledGroupedMoeLocalBytes) {
    return false;
  }
  if (const char* env = std::getenv("LRT_MOE_GROUPED_TILED");
      env != nullptr && absl::string_view(env) == "0") {
    return false;
  }
  return gate_exps.mode == MoeWeightMode::kInt4Block32 &&
         up_exps.mode == MoeWeightMode::kInt4Block32 &&
         down_exps.mode == MoeWeightMode::kInt4Block32 &&
         !gate_exps.zero_point_handle.has_value() &&
         !up_exps.zero_point_handle.has_value() &&
         !down_exps.zero_point_handle.has_value() &&
         gate_exps.scale_blocks_per_group == up_exps.scale_blocks_per_group &&
         hidden_size % 128 == 0 && moe_inter % 128 == 0;
}

bool UseTiledGroupedMoeInt8(const ml_drift::GpuInfo& gpu_info,
                            const GroupedMoeKernels& kernels,
                            const MoeConstantWeightHandles& gate_exps,
                            const MoeConstantWeightHandles& up_exps,
                            const MoeConstantWeightHandles& down_exps,
                            int hidden_size, int moe_inter) {
  if (kernels.mpp || kernels.wave_up || kernels.wave_down) return false;
  if (!gpu_info.IsApiOpenCl() && !gpu_info.IsApiMetal() &&
      !gpu_info.IsApiWebGpu()) {
    return false;
  }
  if (const char* env = std::getenv("LRT_MOE_GROUPED_INT8_TILED");
      env != nullptr && absl::string_view(env) == "0") {
    return false;
  }
  const auto is_sym_int8 = [](const MoeConstantWeightHandles& w) {
    return (w.mode == MoeWeightMode::kInt8PerChannel ||
            w.mode == MoeWeightMode::kInt8Block32) &&
           w.scale_handle.has_value() && !w.zero_point_handle.has_value();
  };
  return is_sym_int8(gate_exps) && is_sym_int8(up_exps) &&
         is_sym_int8(down_exps) && gate_exps.mode == up_exps.mode &&
         hidden_size % 32 == 0 && moe_inter % 32 == 0;
}

GroupedMoeConfig SelectGroupedMoeConfig(
    const ml_drift::GpuInfo& gpu_info,
    const MoeConstantWeightHandles& gate_exps,
    const MoeConstantWeightHandles& up_exps,
    const MoeConstantWeightHandles& down_exps, int num_pairs, int num_experts,
    int hidden_size, int moe_inter) {
  GroupedMoeConfig cfg;
  cfg.kernels = SelectGroupedMoeKernels(
      gpu_info,
      gate_exps.mode == MoeWeightMode::kInt4Block32 &&
          up_exps.mode == MoeWeightMode::kInt4Block32,
      down_exps.mode == MoeWeightMode::kInt4Block32, hidden_size, moe_inter);
  if (cfg.kernels.mpp && SelectMppMoeTile() == 64 && num_pairs >= 64) {
    cfg.kernels.tile = 64;
  } else if (UseTiledGroupedMoeInt4(gpu_info, cfg.kernels, gate_exps, up_exps,
                                    down_exps, hidden_size, moe_inter)) {
    cfg.tiled_int4 = true;
    cfg.kernels.tile = 32;
  } else if (UseTiledGroupedMoeInt8(gpu_info, cfg.kernels, gate_exps, up_exps,
                                    down_exps, hidden_size, moe_inter)) {
    cfg.tiled_int8 = true;
    cfg.kernels.tile = 8;
  }
  // `num_pairs <= INT_MAX` and `tile >= 8`, so this fits in `int`.
  cfg.max_tiles = static_cast<int>((int64_t{num_pairs} + cfg.kernels.tile - 1) /
                                       cfg.kernels.tile +
                                   num_experts);
  return cfg;
}

// Returns the OpenCL `reqd_work_group_size` attribute for 1D workgroups of
// `size` threads (empty on other APIs).
std::string ReqdWorkGroupSize1D(const ml_drift::GpuInfo& gpu_info, int size) {
  return gpu_info.IsApiOpenCl()
             ? absl::StrCat("__attribute__((reqd_work_group_size(", size,
                            ", 1, 1)))\n")
             : "";
}

// Coalesced K-major 4x8 outer-product grouped Sparse MoE INT4 kernel for
// `tile = 32` pairs per expert tile (128-thread workgroup = `16 N-thread-cols
// x 8 M-quads`, `4 tokens x 8 rows` = `8 float4` FP32 accumulators per thread):
// - Stages 2 consecutive `int4` blocks (64 channels, 32B L2-sector coalesced
//   per row) for 128 rows (`64 gate + 64 up` for `up`, `128 down` for `down`)
//   into bank-conflict-free `__local int4 w_raw[(b*4+n)*32+s]`.
// - Unpacks a full 32-channel INT4 block in parallel across all 128 threads
//   (`32 slices x 4 words`) into bank-conflict-free transposed
//   `__local float4 ws[32*32]` (`[k_ch][slice]`) using zero-`floor` bitmask
//   unpack (`^ 0x88888888u`), matching 128B-coalesced `__local float4 xs[32*8]`
//   (`32 tokens x 32 channels`), cutting barriers 2x vs 16-channel staging.
// - Runs a `4 tokens x 8 rows` outer-product `fma()` loop (`8 float4` live
//   accumulators = low register footprint and high SM occupancy, zero `dot()`
//   latency, finer 4-token tail skip `ty * 4 < count`, and barrier-free
//   register-fused SwiGLU/GeGLU epilogue).
std::string EmitCoalescedTiledGroupedMoeInt4Code(
    const ml_drift::GpuInfo& gpu_info, bool is_up, bool use_gelu, int k,
    int scale_blocks_per_group) {
  constexpr int kSuper = 2;  // 2 INT4 blocks = 64 channels per super-block.
  const int super_steps = k / 64;
  const int scale_div = std::max(1, scale_blocks_per_group);
  const int scales_per_row = std::max(1, kSuper / scale_div);
  const std::string reqd128 = ReqdWorkGroupSize1D(gpu_info, 128);

  std::string code =
      absl::StrCat(reqd128, "MAIN_FUNCTION($0) {\n",
                   is_up ? "  args.out.SetBatchRef(0);\n"
                         : "  args.hidden.SetBatchRef(0);\n",
                   "  int tid = ucl::GetLocalId<0>();\n"
                   "  int tile = ucl::GetGroupId<1>();\n"
                   "  int4 tinfo = args.tiles.Read(tile, 0, 0);\n"
                   "  int e = tinfo.x;\n"
                   "  int start = tinfo.y;\n"
                   "  int count = tinfo.z;\n",
                   gpu_info.IsApiWebGpu()
                       ? "  __local int tile_count[1];\n"
                         "  if (tid == 0) {\n"
                         "    tile_count[0] = count;\n"
                         "  }\n"
                         "  count = workgroupUniformLoad(&tile_count[0]);\n"
                       : "",
                   "  if (count == 0) {\n"
                   "    return;\n"
                   "  }\n"
                   "  __local int tok_t[32];\n"
                   "  __local int tok_k[32];\n"
                   "  __local int4 w_raw[256];\n"
                   "  __local float s_raw[",
                   scales_per_row * 4 * 32,
                   "];\n"
                   "  __local float4 xs[256];\n"
                   "  __local float4 ws[1024];\n"
                   "  if (tid < 32) {\n"
                   "    int tt = 0;\n"
                   "    int kk = 0;\n"
                   "    if (tid < count) {\n"
                   "      int4 ov = args.order.Read(start + tid, 0, 0);\n"
                   "      tt = ov.y;\n"
                   "      kk = ov.z;\n"
                   "    }\n"
                   "    tok_t[tid] = tt;\n"
                   "    tok_k[tid] = kk;\n"
                   "  }\n"
                   "  int r0 = e * args.n_rows + ucl::GetGroupId<0>() * ",
                   is_up ? 64 : 128,
                   ";\n"
                   "  int tx = tid & 15;\n"
                   "  int ty = tid >> 4;\n"
                   "  int kl = tid & 1;\n"
                   "  int rb = tid >> 1;\n"
                   "  int xq = tid & 7;\n"
                   "  int xm_base = tid >> 3;\n"
                   "  int us = tid & 31;\n"
                   "  int uw = tid >> 5;\n"
                   "  float4 c8 = ucl::Init<float4>(8.0f);\n");
  for (int m = 0; m < 4; ++m) {
    absl::StrAppend(&code, "  float4 acc_a", m, " = ucl::Init<float4>(0.0f);\n",
                    "  float4 acc_b", m, " = ucl::Init<float4>(0.0f);\n");
  }
  absl::StrAppend(&code, "  for (int c = 0; c < ", super_steps,
                  "; ++c) {\n"
                  "    int blk0 = c * 2;\n");

  // 1. Coalesced K-major loads of 128 rows x 2 INT4 blocks into
  //    bank-conflict-free `w_raw[(kl * 4 + rn) * 32 + rs]`.
  if (is_up) {
    absl::StrAppend(&code,
                    "    {\n"
                    "      int rs = rb >> 2;\n"
                    "      int rn = rb & 3;\n"
                    "      w_raw[(kl * 4 + rn) * 32 + rs] = "
                    "args.gate_w.Read((r0 + rb) * args.w_stride + blk0 + kl);\n"
                    "      w_raw[(kl * 4 + rn) * 32 + (16 + rs)] = "
                    "args.up_w.Read((r0 + rb) * args.w_stride + blk0 + kl);\n"
                    "    }\n");
  } else {
    for (int i = 0; i < 2; ++i) {
      const std::string r_expr =
          i == 0 ? "rb" : absl::StrCat("(rb + ", i * 64, ")");
      absl::StrAppend(&code, "    {\n", "      int r = ", r_expr,
                      ";\n"
                      "      int rs = r >> 2;\n"
                      "      int rn = r & 3;\n"
                      "      w_raw[(kl * 4 + rn) * 32 + rs] = "
                      "args.down_w.Read((r0 + r) * args.w_stride + "
                      "blk0 + kl);\n"
                      "    }\n");
    }
  }

  // 2. Stage scales into bank-conflict-free `s_raw[(sb * 4 + sn) * 32 + ss]`.
  if (scale_div == 1) {
    absl::StrAppend(&code,
                    "    {\n"
                    "      int ss = tid >> 2;\n"
                    "      int sn = tid & 3;\n");
    if (is_up) {
      absl::StrAppend(
          &code,
          "      float4 sv;\n"
          "      if (tid < 64) {\n"
          "        sv = ucl::Convert<float4>(args.gate_s.Read(((r0 + tid) * "
          "args.w_stride + blk0) / 4));\n"
          "      } else {\n"
          "        sv = ucl::Convert<float4>(args.up_s.Read(((r0 + tid - 64) * "
          "args.w_stride + blk0) / 4));\n"
          "      }\n");
    } else {
      absl::StrAppend(
          &code,
          "      float4 sv = ucl::Convert<float4>(args.down_s.Read(((r0 + tid) "
          "* args.w_stride + blk0) / 4));\n");
    }
    absl::StrAppend(&code,
                    "      if ((blk0 & 2) == 0) {\n"
                    "        s_raw[(0 * 4 + sn) * 32 + ss] = sv.x;\n"
                    "        s_raw[(1 * 4 + sn) * 32 + ss] = sv.y;\n"
                    "      } else {\n"
                    "        s_raw[(0 * 4 + sn) * 32 + ss] = sv.z;\n"
                    "        s_raw[(1 * 4 + sn) * 32 + ss] = sv.w;\n"
                    "      }\n"
                    "    }\n");
  } else {
    const int total_scales = 128 * scales_per_row;
    const std::string sidx_expr = ScaleBlockIndexExpr("bi", scale_div);
    absl::StrAppend(&code, "    for (int si = tid; si < ", total_scales,
                    "; si += 128) {\n"
                    "      int sr = si / ",
                    scales_per_row, ";\n", "      int sb = si % ",
                    scales_per_row,
                    ";\n"
                    "      int ss = sr >> 2;\n"
                    "      int sn = sr & 3;\n");
    if (is_up) {
      absl::StrAppend(
          &code,
          "      int rr;\n"
          "      float4 sv;\n"
          "      int sidx;\n"
          "      if (sr < 64) {\n"
          "        rr = r0 + sr;\n"
          "        int bi = rr * args.w_stride + blk0 + sb * ",
          scale_div, ";\n", "        sidx = ", sidx_expr, ";\n",
          "        sv = ucl::Convert<float4>(args.gate_s.Read(sidx / 4));\n"
          "      } else {\n"
          "        rr = r0 + sr - 64;\n"
          "        int bi = rr * args.w_stride + blk0 + sb * ",
          scale_div, ";\n", "        sidx = ", sidx_expr, ";\n",
          "        sv = ucl::Convert<float4>(args.up_s.Read(sidx / 4));\n"
          "      }\n");
    } else {
      absl::StrAppend(
          &code, "      int bi = (r0 + sr) * args.w_stride + blk0 + sb * ",
          scale_div, ";\n", "      int sidx = ", sidx_expr, ";\n",
          "      float4 sv = ucl::Convert<float4>(args.down_s.Read(sidx / "
          "4));\n");
    }
    absl::StrAppend(&code,
                    "      int sci = sidx & 3;\n"
                    "      float sc = sv.w;\n"
                    "      if (sci == 0) { sc = sv.x; }\n"
                    "      else if (sci == 1) { sc = sv.y; }\n"
                    "      else if (sci == 2) { sc = sv.z; }\n"
                    "      s_raw[(sb * 4 + sn) * 32 + ss] = sc;\n"
                    "    }\n");
  }

  // Barrier makes `tok_t`/`tok_k`, `w_raw`, and `s_raw` visible to all threads.
  absl::StrAppend(&code, "    ucl::SyncThreads<WorkGroup, Local>();\n");

  static constexpr const char* kComps[4] = {"x", "y", "z", "w"};
  for (int b = 0; b < kSuper; ++b) {
    const int sb = (scales_per_row == 1) ? 0 : (b / scale_div);
    // 3a. Stage 32 tokens x 32 natural-order channels into `xs[32 * 8]`
    //     (128B coalesced per token).
    for (int i = 0; i < 2; ++i) {
      const std::string xm_expr =
          i == 0 ? "xm_base" : absl::StrCat("(xm_base + ", i * 16, ")");
      absl::StrAppend(&code, "    {\n", "      int xm = ", xm_expr,
                      ";\n"
                      "      float4 xv = ucl::Init<float4>(0.0f);\n"
                      "      if (xm < count) {\n"
                      "        int s_in = (blk0 + ",
                      b, ") * 8 + xq;\n");
      if (is_up) {
        absl::StrAppend(
            &code,
            "        xv = ucl::Convert<float4>(args.x.Read(tok_t[xm], 0, "
            "s_in));\n");
      } else {
        absl::StrAppend(
            &code,
            "        xv = ucl::Convert<float4>(args.hidden.Read(tok_t[xm], "
            "tok_k[xm], s_in));\n");
      }
      absl::StrAppend(&code,
                      "      }\n"
                      "      xs[xm * 8 + xq] = xv;\n"
                      "    }\n");
    }
    // 3b. Unpack all 32 channels x 32 slices in parallel (`128` threads) into
    //     transposed `ws[32 * 32]`.
    absl::StrAppend(&code, "    {\n");
    for (int n = 0; n < 4; ++n) {
      absl::StrAppend(
          &code, "      int4 rw", n, " = w_raw[", (b * 4 + n) * 32,
          " + us];\n"
          "      float sc",
          n, " = s_raw[", (sb * 4 + n) * 32,
          " + us];\n"
          "      int v",
          n, " = rw", n,
          ".w;\n"
          "      if (uw == 0) { v",
          n, " = rw", n,
          ".x; }\n"
          "      else if (uw == 1) { v",
          n, " = rw", n,
          ".y; }\n"
          "      else if (uw == 2) { v",
          n, " = rw", n,
          ".z; }\n"
          "      uint u",
          n, " = ucl::Reinterpret<int, uint>(v", n,
          ") ^ 0x88888888u;\n"
          "      float4 we",
          n, " = (ucl::Convert<float4>(ucl::Reinterpret<uint, uchar4>(u", n,
          " & 0x0F0F0F0Fu)) - c8) * sc", n,
          ";\n"
          "      float4 wo",
          n, " = (ucl::Convert<float4>(ucl::Reinterpret<uint, uchar4>((u", n,
          " >> 4u) & 0x0F0F0F0Fu)) - c8) * sc", n, ";\n");
    }
    absl::StrAppend(
        &code,
        "      int wbase = uw * 256 + us;\n"
        "      ws[wbase + 0 * 32] = ucl::Init<float4>(we0.x, we1.x, we2.x, "
        "we3.x);\n"
        "      ws[wbase + 1 * 32] = ucl::Init<float4>(wo0.x, wo1.x, wo2.x, "
        "wo3.x);\n"
        "      ws[wbase + 2 * 32] = ucl::Init<float4>(we0.y, we1.y, we2.y, "
        "we3.y);\n"
        "      ws[wbase + 3 * 32] = ucl::Init<float4>(wo0.y, wo1.y, wo2.y, "
        "wo3.y);\n"
        "      ws[wbase + 4 * 32] = ucl::Init<float4>(we0.z, we1.z, we2.z, "
        "we3.z);\n"
        "      ws[wbase + 5 * 32] = ucl::Init<float4>(wo0.z, wo1.z, wo2.z, "
        "wo3.z);\n"
        "      ws[wbase + 6 * 32] = ucl::Init<float4>(we0.w, we1.w, we2.w, "
        "we3.w);\n"
        "      ws[wbase + 7 * 32] = ucl::Init<float4>(wo0.w, wo1.w, wo2.w, "
        "wo3.w);\n"
        "    }\n"
        "    ucl::SyncThreads<WorkGroup, Local>();\n"
        "    if (ty * 4 < count) {\n"
        "      int mbase = ty * 4;\n"
        "      for (int q = 0; q < 8; ++q) {\n");
    for (int m = 0; m < 4; ++m) {
      absl::StrAppend(&code, "        float4 x", m, " = xs[(mbase + ", m,
                      ") * 8 + q];\n");
    }
    for (int kc = 0; kc < 4; ++kc) {
      absl::StrAppend(&code, "        {\n", "          int kidx = (q * 4 + ",
                      kc, ") * 32 + tx;\n", "          float4 wa = ws[kidx];\n",
                      "          float4 wb = ws[kidx + 16];\n");
      for (int m = 0; m < 4; ++m) {
        absl::StrAppend(&code, "          acc_a", m,
                        " = fma(wa, ucl::Init<float4>(x", m, ".", kComps[kc],
                        "), acc_a", m, ");\n", "          acc_b", m,
                        " = fma(wb, ucl::Init<float4>(x", m, ".", kComps[kc],
                        "), acc_b", m, ");\n");
      }
      absl::StrAppend(&code, "        }\n");
    }
    absl::StrAppend(&code,
                    "      }\n"
                    "    }\n"
                    "    ucl::SyncThreads<WorkGroup, Local>();\n");
  }
  absl::StrAppend(&code, "  }\n");

  // 4. Barrier-free epilogue: each thread already owns both `gate` (`acc_a`)
  //    and `up` (`acc_b`) for slice `tx`, or two `down` slices `tx`, `tx+16`.
  if (is_up) {
    absl::StrAppend(&code, "  int out_s = ucl::GetGroupId<0>() * 16 + tx;\n");
    for (int m = 0; m < 4; ++m) {
      absl::StrAppend(
          &code, "  {\n", "    int tm = ty * 4 + ", m,
          ";\n"
          "    if (tm < count) {\n"
          "      float4 gv = acc_a",
          m, ";\n", "      float4 uv = acc_b", m, ";\n",
          EmitGatedActivation(use_gelu, "      "),
          "      float4 res = act * uv;\n"
          "      { args.out::type lrt_wv = ucl::Convert<args.out::type>(res); "
          "args.out.Write(lrt_wv, tok_t[tm], tok_k[tm], out_s); }\n"
          "    }\n"
          "  }\n");
    }
  } else {
    absl::StrAppend(&code,
                    "  int out_s0 = ucl::GetGroupId<0>() * 32 + tx;\n"
                    "  int out_s1 = out_s0 + 16;\n");
    for (int m = 0; m < 4; ++m) {
      absl::StrAppend(
          &code, "  {\n", "    int tm = ty * 4 + ", m,
          ";\n"
          "    if (tm < count) {\n"
          "      { args.out::type lrt_wv = ucl::Convert<args.out::type>(acc_a",
          m,
          "); args.out.Write(lrt_wv, tok_t[tm], tok_k[tm], out_s0); }\n"
          "      { args.out::type lrt_wv = ucl::Convert<args.out::type>(acc_b",
          m,
          "); args.out.Write(lrt_wv, tok_t[tm], tok_k[tm], out_s1); }\n"
          "    }\n"
          "  }\n");
    }
  }
  absl::StrAppend(&code, "}\n");
  return code;
}

// 64-thread `tile = 8`, `chunk <= 256` grouped Sparse MoE INT8 kernel
// (`32` scalar FP32 accumulators/thread = 4 rows x 8 tokens on BOTH `up` and
// `down`, zero register spills, `<= 12.1 KiB` local memory fitting WebGPU's
// 16 KiB minimum):
// - For `up`, the two 32-lane halves own `gate` and `up` for 128 rows across
//   all 8 tokens (zero duplicate weight loads across warps, `ex[32*8]` =
//   4 KiB).
// - For `down`, all 64 threads own 64 distinct row slices (256 output rows)
//   across all 8 tokens (2x weight reuse vs legacy `tpt = 4`, only 4 barriers
//   total for `K = 512`).
// - Uses a compact native inner loop, 1-op UB-free `ucl::Reinterpret<uint,
//   uchar4>(ucl::Reinterpret<int, uint>(w) ^ 0x80808080u) - 128.0f` unpack,
//   hoisted epilogue-only scales for `kInt8PerChannel`, and 1-scale-per-32-ch
//   loading for symmetric `kInt8Block32` (`Q8_0`).
std::string EmitFastGroupedMoeInt8Code(const ml_drift::GpuInfo& gpu_info,
                                       bool is_up, bool use_gelu, int k,
                                       bool is_block32) {
  int chunk = 32;
  for (int c : {256, 128, 64, 32}) {
    if (k % c == 0) {
      chunk = c;
      break;
    }
  }
  const int chunk_slices = chunk / 4;
  const int packs_per_chunk = chunk / 16;
  const int blocks32_per_chunk = chunk / 32;
  const int blocks32_per_row = k / 32;
  const std::string reqd64 = ReqdWorkGroupSize1D(gpu_info, 64);

  std::string code = absl::StrCat(
      reqd64, "MAIN_FUNCTION($0) {\n",
      is_up ? "  args.out.SetBatchRef(0);\n"
            : "  args.hidden.SetBatchRef(0);\n",
      "  int tid = ucl::GetLocalId<0>();\n",
      is_up ? "  int s_out = ucl::GetGroupId<0>() * 32 + (tid & 31);\n"
            : "  int s_out = ucl::GetGroupId<0>() * 64 + tid;\n",
      "  int tile = ucl::GetGroupId<1>();\n"
      "  int4 tinfo = args.tiles.Read(tile, 0, 0);\n"
      "  int e = tinfo.x;\n"
      "  int start = tinfo.y;\n"
      "  int count = tinfo.z;\n",
      gpu_info.IsApiWebGpu()
          ? "  __local int tile_count[1];\n"
            "  if (tid == 0) {\n"
            "    tile_count[0] = count;\n"
            "  }\n"
            "  ucl::SyncThreads<WorkGroup, Local>();\n"
            "  count = workgroupUniformLoad(&tile_count[0]);\n"
          : "",
      "  if (count == 0) {\n"
      "    return;\n"
      "  }\n"
      "  __local float4 xs[",
      8 * chunk_slices,
      "];\n"
      "  __local int tok_t[8];\n"
      "  __local int tok_k[8];\n"
      "  if (tid < 8) {\n"
      "    int tt = 0;\n"
      "    int kk = 0;\n"
      "    if (tid < count) {\n"
      "      int4 ov = args.order.Read(start + tid, 0, 0);\n"
      "      tt = ov.y;\n"
      "      kk = ov.z;\n"
      "    }\n"
      "    tok_t[tid] = tt;\n"
      "    tok_k[tid] = kk;\n"
      "  }\n"
      "  ucl::SyncThreads<WorkGroup, Local>();\n"
      "  int r0 = e * args.n_rows + min(s_out, args.n_slices - 1) * 4;\n"
      "  float4 c128 = ucl::Init<float4>(128.0f);\n");

  for (int m = 0; m < 4; ++m) {
    for (int j = 0; j < 8; ++j) {
      absl::StrAppend(&code, "  float a_", m, "_", j, " = 0.0f;\n");
    }
  }

  absl::StrAppend(&code, "  for (int c = 0; c < ", k / chunk,
                  "; ++c) {\n"
                  "    for (int i = tid; i < ",
                  8 * chunk_slices,
                  "; i += 64) {\n"
                  "      int j = i / ",
                  chunk_slices,
                  ";\n"
                  "      float4 xv = ucl::Init<float4>(0.0f);\n"
                  "      if (j < count) {\n");
  if (is_up) {
    absl::StrAppend(&code,
                    "        xv = ucl::Convert<float4>(args.x.Read(tok_t[j], "
                    "0, c * ",
                    chunk_slices, " + i % ", chunk_slices, "));\n");
  } else {
    absl::StrAppend(
        &code,
        "        xv = ucl::Convert<float4>(args.hidden.Read(tok_t[j], "
        "tok_k[j], c * ",
        chunk_slices, " + i % ", chunk_slices, "));\n");
  }
  absl::StrAppend(&code,
                  "      }\n"
                  "      xs[i] = xv;\n"
                  "    }\n"
                  "    ucl::SyncThreads<WorkGroup, Local>();\n"
                  "    if (s_out < args.n_slices) {\n");

  static constexpr const char* kComps[4] = {"x", "y", "z", "w"};
  auto emit_pack_body = [&](absl::string_view indent) {
    if (is_up) {
      absl::StrAppend(&code, indent, "int4 rw0, rw1, rw2, rw3;\n", indent,
                      "if (tid < 32) {\n");
      for (int m = 0; m < 4; ++m) {
        absl::StrAppend(&code, indent, "  rw", m, " = args.gate_w.Read((r0 + ",
                        m, ") * args.w_stride + blk);\n");
      }
      absl::StrAppend(&code, indent, "} else {\n");
      for (int m = 0; m < 4; ++m) {
        absl::StrAppend(&code, indent, "  rw", m, " = args.up_w.Read((r0 + ", m,
                        ") * args.w_stride + blk);\n");
      }
      absl::StrAppend(&code, indent, "}\n");
    } else {
      for (int m = 0; m < 4; ++m) {
        absl::StrAppend(&code, indent, "int4 rw", m,
                        " = args.down_w.Read((r0 + ", m,
                        ") * args.w_stride + blk);\n");
      }
    }
    for (int qi = 0; qi < 4; ++qi) {
      absl::StrAppend(&code, indent, "{\n", indent, "  int xbase = b * 4 + ",
                      qi, ";\n");
      for (int j = 0; j < 8; ++j) {
        absl::StrAppend(&code, indent, "  float4 x", j, " = xs[xbase + ",
                        j * chunk_slices, "];\n");
      }
      for (int m = 0; m < 4; ++m) {
        absl::StrAppend(&code, indent, "  {\n", indent,
                        "    uint u = ucl::Reinterpret<int, uint>(rw", m, ".",
                        kComps[qi], ") ^ 0x80808080u;\n", indent,
                        "    float4 wv = (ucl::Convert<float4>("
                        "ucl::Reinterpret<uint, uchar4>(u)) - c128)",
                        is_block32 ? absl::StrCat(" * sc", m) : std::string(),
                        ";\n");
        for (int j = 0; j < 8; ++j) {
          absl::StrAppend(&code, indent, "    a_", m, "_", j, " += dot(x", j,
                          ", wv);\n");
        }
        absl::StrAppend(&code, indent, "  }\n");
      }
      absl::StrAppend(&code, indent, "}\n");
    }
  };

  if (is_block32) {
    absl::StrAppend(&code, "      for (int b32 = 0; b32 < ", blocks32_per_chunk,
                    "; ++b32) {\n"
                    "        int blk32 = c * ",
                    blocks32_per_chunk, " + b32;\n");
    for (int m = 0; m < 4; ++m) {
      absl::StrAppend(&code, "        int sidx", m, " = (r0 + ", m, ") * ",
                      blocks32_per_row, " + blk32;\n");
      if (is_up) {
        absl::StrAppend(&code, "        float4 sv", m, ";\n",
                        "        if (tid < 32) {\n", "          sv", m,
                        " = ucl::Convert<float4>(args.gate_s.Read(sidx", m,
                        " / 4));\n", "        } else {\n", "          sv", m,
                        " = ucl::Convert<float4>(args.up_s.Read(sidx", m,
                        " / 4));\n", "        }\n");
      } else {
        absl::StrAppend(&code, "        float4 sv", m,
                        " = ucl::Convert<float4>(args.down_s.Read(sidx", m,
                        " / 4));\n");
      }
      absl::StrAppend(&code, "        int sci", m, " = sidx", m, " & 3;\n",
                      "        float sc", m, " = sv", m, ".w;\n",
                      "        if (sci", m, " == 0) { sc", m, " = sv", m,
                      ".x; }\n"
                      "        else if (sci",
                      m, " == 1) { sc", m, " = sv", m,
                      ".y; }\n"
                      "        else if (sci",
                      m, " == 2) { sc", m, " = sv", m, ".z; }\n");
    }
    absl::StrAppend(&code,
                    "        for (int sub = 0; sub < 2; ++sub) {\n"
                    "          int b = b32 * 2 + sub;\n"
                    "          int blk = c * ",
                    packs_per_chunk, " + b;\n");
    emit_pack_body("          ");
    absl::StrAppend(&code,
                    "        }\n"
                    "      }\n");
  } else {
    absl::StrAppend(&code, "      for (int b = 0; b < ", packs_per_chunk,
                    "; ++b) {\n"
                    "        int blk = c * ",
                    packs_per_chunk, " + b;\n");
    emit_pack_body("        ");
    absl::StrAppend(&code, "      }\n");
  }

  absl::StrAppend(&code,
                  "    }\n"
                  "    ucl::SyncThreads<WorkGroup, Local>();\n"
                  "  }\n");

  if (is_up) {
    absl::StrAppend(&code,
                    "  __local float4 ex[256];\n"
                    "  if (tid >= 32 && s_out < args.n_slices) {\n");
    if (!is_block32) {
      absl::StrAppend(
          &code,
          "    float4 su = ucl::Convert<float4>(args.up_s.Read(r0 / 4));\n");
    }
    for (int j = 0; j < 8; ++j) {
      absl::StrAppend(&code, "    ex[(tid - 32) * 8 + ", j,
                      "] = ucl::Init<float4>(a_0_", j, ", a_1_", j, ", a_2_", j,
                      ", a_3_", j, ")", is_block32 ? "" : " * su", ";\n");
    }
    absl::StrAppend(&code,
                    "  }\n"
                    "  ucl::SyncThreads<WorkGroup, Local>();\n"
                    "  if (tid < 32 && s_out < args.n_slices) {\n");
    if (!is_block32) {
      absl::StrAppend(
          &code,
          "    float4 sg = ucl::Convert<float4>(args.gate_s.Read(r0 / 4));\n");
    }
    for (int j = 0; j < 8; ++j) {
      absl::StrAppend(&code, "    if (", j, " < count) {\n",
                      "      float4 gv = ucl::Init<float4>(a_0_", j, ", a_1_",
                      j, ", a_2_", j, ", a_3_", j, ")",
                      is_block32 ? "" : " * sg",
                      ";\n"
                      "      float4 uv = ex[tid * 8 + ",
                      j, "];\n", EmitGatedActivation(use_gelu, "      "),
                      "      float4 res = act * uv;\n"
                      "      { args.out::type lrt_wv = "
                      "ucl::Convert<args.out::type>(res); "
                      "args.out.Write(lrt_wv, tok_t[",
                      j, "], tok_k[", j,
                      "], s_out); }\n"
                      "    }\n");
    }
    absl::StrAppend(&code, "  }\n}\n");
  } else {
    absl::StrAppend(&code, "  if (s_out < args.n_slices) {\n");
    if (!is_block32) {
      absl::StrAppend(
          &code,
          "    float4 sd = ucl::Convert<float4>(args.down_s.Read(r0 / 4));\n");
    }
    for (int j = 0; j < 8; ++j) {
      absl::StrAppend(&code, "    if (", j, " < count) {\n",
                      "      float4 res = ucl::Init<float4>(a_0_", j, ", a_1_",
                      j, ", a_2_", j, ", a_3_", j, ")",
                      is_block32 ? "" : " * sd",
                      ";\n"
                      "      { args.out::type lrt_wv = "
                      "ucl::Convert<args.out::type>(res); "
                      "args.out.Write(lrt_wv, tok_t[",
                      j, "], tok_k[", j,
                      "], s_out); }\n"
                      "    }\n");
    }
    absl::StrAppend(&code, "  }\n}\n");
  }
  return code;
}

// State shared by the token-grouped expert kernels (see
// `AddGroupedMoeExperts`).
struct GroupedMoeLowering {
  MlDriftBuildContext& ctx;
  const SparseMoeGatedMlpOperation& data;
  const ml_drift::GpuInfo& gpu_info;
  ml_drift::DataType float_type;
  int seq_len;
  int top_k;
  int hidden_size;
  int moe_inter;
  GroupedMoeConfig cfg;
  // Outputs of `AddMoeGroupTokensOp`.
  MlDriftTensorHandle order;
  MlDriftTensorHandle tiles;
  bool use_coal128 = false;
  int num_pairs = 0;
};

// Input channels staged per pass by the wave kernels.
constexpr int kMoeWaveChannels = 256;

// Step 2 (`moe_up_swiglu_{mpp,wave,grouped}`): gate / up projections of
// every tile of pairs plus the gated activation, into `exp_hidden`.
void AddGroupedMoeUpOp(const GroupedMoeLowering& g,
                       const MlDriftTensorHandle& input,
                       const MoeConstantWeightHandles& gate_exps,
                       const MoeConstantWeightHandles& up_exps,
                       const MlDriftTensorHandle& exp_hidden) {
  MlDriftBuildContext& ctx = g.ctx;
  const SparseMoeGatedMlpOperation& data = g.data;
  const int hidden_size = g.hidden_size;
  const int moe_inter = g.moe_inter;
  const int tile = g.cfg.kernels.tile;
  const int max_tiles = g.cfg.max_tiles;
  const int wave_ch = kMoeWaveChannels;
  const MlDriftTensorHandle& order = g.order;
  const MlDriftTensorHandle& tiles = g.tiles;
  const std::string reqd64 = ReqdWorkGroupSize1D(g.gpu_info, 64);
  if (g.cfg.kernels.mpp) {
    const int blocks = hidden_size / 32;
    const bool tile64 = tile == 64;
    if (g.use_coal128) {
      auto up_op = std::make_unique<FixedWorkgroupOp>(
          ml_drift::int3((moe_inter / 64) * 128, max_tiles, 1),
          ml_drift::int3(128, 1, 1));
      up_op->AddSrcTensor("a_lin", input.tensor_desc);
      up_op->AddSrcTensor("tiles", tiles.tensor_desc);
      up_op->AddSrcTensor("gate_w", gate_exps.weight_handle.tensor_desc);
      up_op->AddSrcTensor("up_w", up_exps.weight_handle.tensor_desc);
      up_op->AddSrcTensor("gate_s", gate_exps.scale_handle->tensor_desc);
      up_op->AddSrcTensor("up_s", up_exps.scale_handle->tensor_desc);
      std::vector<MlDriftTensorHandle> srcs = {input,
                                               tiles,
                                               gate_exps.weight_handle,
                                               up_exps.weight_handle,
                                               *gate_exps.scale_handle,
                                               *up_exps.scale_handle};
      const bool has_gate_zp = gate_exps.zero_point_handle.has_value();
      const bool has_up_zp = up_exps.zero_point_handle.has_value();
      if (has_gate_zp) {
        up_op->AddSrcTensor("gate_zp",
                            gate_exps.zero_point_handle->tensor_desc);
        srcs.push_back(*gate_exps.zero_point_handle);
      }
      if (has_up_zp) {
        up_op->AddSrcTensor("up_zp", up_exps.zero_point_handle->tensor_desc);
        srcs.push_back(*up_exps.zero_point_handle);
      }
      up_op->AddDstTensor("out", exp_hidden.tensor_desc);
      up_op->args_.AddInt("n_rows", moe_inter);
      up_op->args_.AddInt("w_stride", blocks);
      up_op->args_.AddInt("num_pairs", g.num_pairs);
      up_op->args_.AddInt("a_rows", g.num_pairs + 64);
      up_op->code_ = EmitMppMoeKernelCoalesced(
          /*up=*/true, data.use_gelu, blocks, hidden_size, has_gate_zp,
          has_up_zp, /*has_down_zp=*/false, gate_exps.scale_blocks_per_group,
          up_exps.scale_blocks_per_group, tile64, UseMppMoeDbuf(),
          UseMppMoeF16Acc());
      ctx.gpu_model_builder->AddGpuOperation(
          srcs, {exp_hidden}, std::move(up_op), "moe_up_swiglu_mpp");
      return;
    }
    constexpr int kRowsPerWg = 64;
    auto up_op = std::make_unique<FixedWorkgroupOp>(
        ml_drift::int3((moe_inter / kRowsPerWg) * 128, max_tiles, 1),
        ml_drift::int3(128, 1, 1));
    up_op->AddSrcTensor("x", input.tensor_desc);
    up_op->AddSrcTensor("order", order.tensor_desc);
    up_op->AddSrcTensor("tiles", tiles.tensor_desc);
    up_op->AddSrcTensor("gate_w", gate_exps.weight_handle.tensor_desc);
    up_op->AddSrcTensor("up_w", up_exps.weight_handle.tensor_desc);
    up_op->AddSrcTensor("gate_s", gate_exps.scale_handle->tensor_desc);
    up_op->AddSrcTensor("up_s", up_exps.scale_handle->tensor_desc);
    std::vector<MlDriftTensorHandle> srcs = {
        input,
        order,
        tiles,
        gate_exps.weight_handle,
        up_exps.weight_handle,
        *gate_exps.scale_handle,
        *up_exps.scale_handle};
    const bool has_gate_zp = gate_exps.zero_point_handle.has_value();
    const bool has_up_zp = up_exps.zero_point_handle.has_value();
    if (has_gate_zp) {
      up_op->AddSrcTensor("gate_zp", gate_exps.zero_point_handle->tensor_desc);
      srcs.push_back(*gate_exps.zero_point_handle);
    }
    if (has_up_zp) {
      up_op->AddSrcTensor("up_zp", up_exps.zero_point_handle->tensor_desc);
      srcs.push_back(*up_exps.zero_point_handle);
    }
    up_op->AddDstTensor("out", exp_hidden.tensor_desc);
    up_op->args_.AddInt("n_rows", moe_inter);
    up_op->args_.AddInt("w_stride", blocks);
    up_op->code_ = EmitMppMoeKernel(
        /*up=*/true, data.use_gelu, blocks, has_gate_zp, has_up_zp,
        /*has_down_zp=*/false, gate_exps.scale_blocks_per_group,
        up_exps.scale_blocks_per_group, tile64, UseMppMoePipeline());
    ctx.gpu_model_builder->AddGpuOperation(
        srcs, {exp_hidden}, std::move(up_op), "moe_up_swiglu_mpp");
  } else if (g.cfg.kernels.wave_up) {
    auto up_op = std::make_unique<FixedWorkgroupOp>(
        ml_drift::int3(moe_inter, max_tiles, 1), ml_drift::int3(128, 1, 1));
    up_op->AddSrcTensor("x", input.tensor_desc);
    up_op->AddSrcTensor("order", order.tensor_desc);
    up_op->AddSrcTensor("tiles", tiles.tensor_desc);
    up_op->AddSrcTensor("gate_w", gate_exps.weight_handle.tensor_desc);
    up_op->AddSrcTensor("up_w", up_exps.weight_handle.tensor_desc);
    up_op->AddSrcTensor("gate_s", gate_exps.scale_handle->tensor_desc);
    up_op->AddSrcTensor("up_s", up_exps.scale_handle->tensor_desc);
    up_op->AddDstTensor("out", exp_hidden.tensor_desc);
    up_op->args_.AddInt("n_rows", moe_inter);
    up_op->args_.AddInt("w_stride", hidden_size / 32);
    std::string code = absl::StrCat(
        "#pragma OPENCL EXTENSION ucl_wave_matrix: enable\n"
        "MAIN_FUNCTION($0) {\n"
        "  args.out.SetBatchRef(0);\n",
        EmitWaveMoeBody(
            tile, wave_ch, hidden_size,
            {{"gate_w", "gate_s", gate_exps.scale_blocks_per_group},
             {"up_w", "up_s", up_exps.scale_blocks_per_group}},
            absl::StrCat("ucl::Convert<float4>(args.x.Read(tok_t[j], "
                         "0, c * ",
                         wave_ch / 4, " + i % ", wave_ch / 4, "))")),
        EmitWaveMoeStore(tile, 0), "  float4 gr[", tile / 4,
        "];\n"
        "  for (int r = 0; r < ",
        tile / 4,
        "; ++r) {\n"
        "    gr[r] = ost4[r * 128 + tid];\n"
        "  }\n"
        "  ucl::SyncThreads<WorkGroup, Local>();\n",
        EmitWaveMoeStore(tile, 1), "  for (int r = 0; r < ", tile / 4,
        "; ++r) {\n"
        "    int i = r * 128 + tid;\n"
        "    int j = i / 32;\n"
        "    int sl = i % 32;\n"
        "    if (j < count) {\n"
        "      float4 gv = gr[r];\n"
        "      float4 uv = ost4[i];\n",
        EmitGatedActivation(data.use_gelu, "      "),
        "      float4 res = act * uv;\n"
        "      { args.out::type lrt_wv = ucl::Convert<args.out::type>(res); "
        "args.out.Write(lrt_wv, tok_t[j], tok_k[j], row_base / 4 + sl); }\n"
        "    }\n"
        "  }\n"
        "}\n");
    up_op->code_ = std::move(code);
    ctx.gpu_model_builder->AddGpuOperation(
        {input, order, tiles, gate_exps.weight_handle, up_exps.weight_handle,
         *gate_exps.scale_handle, *up_exps.scale_handle},
        {exp_hidden}, std::move(up_op), "moe_up_swiglu_wave");
  } else if (g.cfg.tiled_int4) {
    auto up_op = std::make_unique<FixedWorkgroupOp>(
        ml_drift::int3((moe_inter / 64) * 128, max_tiles, 1),
        ml_drift::int3(128, 1, 1));
    up_op->AddSrcTensor("x", input.tensor_desc);
    up_op->AddSrcTensor("order", order.tensor_desc);
    up_op->AddSrcTensor("tiles", tiles.tensor_desc);
    up_op->AddSrcTensor("gate_w", gate_exps.weight_handle.tensor_desc);
    up_op->AddSrcTensor("up_w", up_exps.weight_handle.tensor_desc);
    up_op->AddSrcTensor("gate_s", gate_exps.scale_handle->tensor_desc);
    up_op->AddSrcTensor("up_s", up_exps.scale_handle->tensor_desc);
    up_op->AddDstTensor("out", exp_hidden.tensor_desc);
    up_op->args_.AddInt("n_rows", moe_inter);
    up_op->args_.AddInt("w_stride", hidden_size / 32);
    up_op->code_ = EmitCoalescedTiledGroupedMoeInt4Code(
        g.gpu_info, /*is_up=*/true, data.use_gelu, hidden_size,
        gate_exps.scale_blocks_per_group);
    ctx.gpu_model_builder->AddGpuOperation(
        {input, order, tiles, gate_exps.weight_handle, up_exps.weight_handle,
         *gate_exps.scale_handle, *up_exps.scale_handle},
        {exp_hidden}, std::move(up_op), "moe_up_swiglu_grouped");
  } else if (g.cfg.tiled_int8) {
    const int n_slices = moe_inter / 4;
    auto up_op = std::make_unique<FixedWorkgroupOp>(
        ml_drift::int3(((n_slices + 31) / 32) * 64, max_tiles, 1),
        ml_drift::int3(64, 1, 1));
    up_op->AddSrcTensor("x", input.tensor_desc);
    up_op->AddSrcTensor("order", order.tensor_desc);
    up_op->AddSrcTensor("tiles", tiles.tensor_desc);
    up_op->AddSrcTensor("gate_w", gate_exps.weight_handle.tensor_desc);
    up_op->AddSrcTensor("up_w", up_exps.weight_handle.tensor_desc);
    up_op->AddSrcTensor("gate_s", gate_exps.scale_handle->tensor_desc);
    up_op->AddSrcTensor("up_s", up_exps.scale_handle->tensor_desc);
    up_op->AddDstTensor("out", exp_hidden.tensor_desc);
    up_op->args_.AddInt("n_rows", moe_inter);
    up_op->args_.AddInt("n_slices", n_slices);
    up_op->args_.AddInt("w_stride", hidden_size / 16);
    up_op->code_ = EmitFastGroupedMoeInt8Code(
        g.gpu_info, /*is_up=*/true, data.use_gelu, hidden_size,
        gate_exps.mode == MoeWeightMode::kInt8Block32);
    ctx.gpu_model_builder->AddGpuOperation(
        {input, order, tiles, gate_exps.weight_handle, up_exps.weight_handle,
         *gate_exps.scale_handle, *up_exps.scale_handle},
        {exp_hidden}, std::move(up_op), "moe_up_swiglu_grouped");
  } else {
    const int chunk =
        MoeGroupChunk(hidden_size, MoeGroupInputs(gate_exps.mode));
    const int n_slices = moe_inter / 4;
    auto up_op = std::make_unique<FixedWorkgroupOp>(
        ml_drift::int3(((n_slices + 31) / 32) * 64, max_tiles, 1),
        ml_drift::int3(64, 1, 1));
    up_op->AddSrcTensor("x", input.tensor_desc);
    up_op->AddSrcTensor("order", order.tensor_desc);
    up_op->AddSrcTensor("tiles", tiles.tensor_desc);
    up_op->AddSrcTensor("gate_w", gate_exps.weight_handle.tensor_desc);
    up_op->AddSrcTensor("up_w", up_exps.weight_handle.tensor_desc);
    std::vector<MlDriftTensorHandle> srcs = {
        input, order, tiles, gate_exps.weight_handle, up_exps.weight_handle};
    if (gate_exps.scale_handle.has_value()) {
      up_op->AddSrcTensor("gate_s", gate_exps.scale_handle->tensor_desc);
      up_op->AddSrcTensor("up_s", up_exps.scale_handle->tensor_desc);
      srcs.push_back(*gate_exps.scale_handle);
      srcs.push_back(*up_exps.scale_handle);
    }
    up_op->AddDstTensor("out", exp_hidden.tensor_desc);
    up_op->args_.AddInt("n_rows", moe_inter);
    up_op->args_.AddInt("n_slices", n_slices);
    up_op->args_.AddInt("w_stride",
                        MoeWeightStride(gate_exps.mode, hidden_size));
    std::string code = absl::StrCat(reqd64, "MAIN_FUNCTION($0) {\n",
                                    "  args.out.SetBatchRef(0);\n");
    absl::StrAppend(
        &code, EmitScalarGroupedBody(
                   gate_exps.mode, hidden_size, chunk,
                   {{"gate_w", "gate_s", gate_exps.scale_blocks_per_group},
                    {"up_w", "up_s", up_exps.scale_blocks_per_group}},
                   /*split_tokens=*/false,
                   absl::StrCat("ucl::Convert<float4>(args.x.Read(tok_t[j], 0, "
                                "c * ",
                                chunk / 4, " + i % ", chunk / 4, "))")));
    // The `up` half hands its rows to the `gate` half, which writes the
    // activated products.
    absl::StrAppend(&code, "  __local float4 ex[", 32 * kMoeGroupTile, "];\n",
                    "  if (tid >= 32) {\n");
    for (int j = 0; j < kMoeGroupTile; ++j) {
      absl::StrAppend(&code, "    ex[(tid - 32) * ", kMoeGroupTile, " + ", j,
                      "] = ucl::Init<float4>(a0_0_", j, ", a0_1_", j, ", a0_2_",
                      j, ", a0_3_", j, ");\n");
    }
    absl::StrAppend(&code,
                    "  }\n"
                    "  ucl::SyncThreads<WorkGroup, Local>();\n"
                    "  if (tid < 32 && s_out < args.n_slices) {\n");
    for (int j = 0; j < kMoeGroupTile; ++j) {
      absl::StrAppend(&code, "    if (", j, " < count) {\n",
                      "      float4 gv = ucl::Init<float4>(a0_0_", j, ", a0_1_",
                      j, ", a0_2_", j, ", a0_3_", j, ");\n",
                      "      float4 uv = ex[tid * ", kMoeGroupTile, " + ", j,
                      "];\n");
      absl::StrAppend(&code, EmitGatedActivation(data.use_gelu, "      "));
      absl::StrAppend(&code, "      float4 res = act * uv;\n",
                      "      { args.out::type lrt_wv = "
                      "ucl::Convert<args.out::type>(res); "
                      "args.out.Write(lrt_wv, tok_t[",
                      j, "], tok_k[", j, "], s_out); }\n", "    }\n");
    }
    absl::StrAppend(&code, "  }\n}\n");
    up_op->code_ = std::move(code);
    ctx.gpu_model_builder->AddGpuOperation(srcs, {exp_hidden}, std::move(up_op),
                                           "moe_up_swiglu_grouped");
  }
}

// Step 3 (`moe_down_{mpp,wave,grouped}`): down projection of every tile of
// pairs into per-pair rows; returns the `[top_k, seq_len, hidden_size]`
// pair rows.
MlDriftTensorHandle AddGroupedMoeDownOp(
    const GroupedMoeLowering& g, const MlDriftTensorHandle& exp_hidden,
    const MoeConstantWeightHandles& down_exps) {
  MlDriftBuildContext& ctx = g.ctx;
  const SparseMoeGatedMlpOperation& data = g.data;
  const int hidden_size = g.hidden_size;
  const int moe_inter = g.moe_inter;
  const int tile = g.cfg.kernels.tile;
  const int max_tiles = g.cfg.max_tiles;
  const int wave_ch = kMoeWaveChannels;
  const MlDriftTensorHandle& order = g.order;
  const MlDriftTensorHandle& tiles = g.tiles;
  const std::string reqd64 = ReqdWorkGroupSize1D(g.gpu_info, 64);
  const ml_drift::DataType float_type = g.float_type;
  const int seq_len = g.seq_len;
  const int top_k = g.top_k;
  // Linear buffers like `order` / `tiles`: `top_k * hidden_size / 4` slices
  // can exceed 2D texture limits.
  ml_drift::TensorDescriptor pair_out_desc =
      ml_drift::CreateHwcTensorDescriptor(
          float_type, ml_drift::TensorStorageType::kBuffer,
          ml_drift::HWC(top_k, seq_len, hidden_size));
  MlDriftTensorHandle pair_out =
      ctx.gpu_model_builder->AddTensor(pair_out_desc);
  if (g.cfg.kernels.mpp) {
    const int blocks = moe_inter / 32;
    const bool tile64 = tile == 64;
    if (g.use_coal128) {
      auto down_op = std::make_unique<FixedWorkgroupOp>(
          ml_drift::int3((hidden_size / 128) * 128, max_tiles, 1),
          ml_drift::int3(128, 1, 1));
      down_op->AddSrcTensor("a_lin", exp_hidden.tensor_desc);
      down_op->AddSrcTensor("order", order.tensor_desc);
      down_op->AddSrcTensor("tiles", tiles.tensor_desc);
      down_op->AddSrcTensor("down_w", down_exps.weight_handle.tensor_desc);
      down_op->AddSrcTensor("down_s", down_exps.scale_handle->tensor_desc);
      std::vector<MlDriftTensorHandle> srcs = {exp_hidden, order, tiles,
                                               down_exps.weight_handle,
                                               *down_exps.scale_handle};
      const bool has_down_zp = down_exps.zero_point_handle.has_value();
      if (has_down_zp) {
        down_op->AddSrcTensor("down_zp",
                              down_exps.zero_point_handle->tensor_desc);
        srcs.push_back(*down_exps.zero_point_handle);
      }
      down_op->AddDstTensor("out", pair_out.tensor_desc);
      down_op->args_.AddInt("n_rows", hidden_size);
      down_op->args_.AddInt("w_stride", blocks);
      down_op->args_.AddInt("a_rows", g.num_pairs + 64);
      down_op->code_ = EmitMppMoeKernelCoalesced(
          /*up=*/false, data.use_gelu, blocks, moe_inter,
          /*has_gate_zp=*/false, /*has_up_zp=*/false, has_down_zp,
          down_exps.scale_blocks_per_group, /*scale_div_1=*/1, tile64,
          UseMppMoeDbuf(), UseMppMoeF16Acc());
      ctx.gpu_model_builder->AddGpuOperation(
          srcs, {pair_out}, std::move(down_op), "moe_down_mpp");
      return pair_out;
    }
    constexpr int kRowsPerWg = 128;
    auto down_op = std::make_unique<FixedWorkgroupOp>(
        ml_drift::int3((hidden_size / kRowsPerWg) * 128, max_tiles, 1),
        ml_drift::int3(128, 1, 1));
    down_op->AddSrcTensor("hidden", exp_hidden.tensor_desc);
    down_op->AddSrcTensor("order", order.tensor_desc);
    down_op->AddSrcTensor("tiles", tiles.tensor_desc);
    down_op->AddSrcTensor("down_w", down_exps.weight_handle.tensor_desc);
    down_op->AddSrcTensor("down_s", down_exps.scale_handle->tensor_desc);
    std::vector<MlDriftTensorHandle> srcs = {
        exp_hidden, order, tiles, down_exps.weight_handle,
        *down_exps.scale_handle};
    const bool has_down_zp = down_exps.zero_point_handle.has_value();
    if (has_down_zp) {
      down_op->AddSrcTensor("down_zp",
                            down_exps.zero_point_handle->tensor_desc);
      srcs.push_back(*down_exps.zero_point_handle);
    }
    down_op->AddDstTensor("out", pair_out.tensor_desc);
    down_op->args_.AddInt("n_rows", hidden_size);
    down_op->args_.AddInt("w_stride", blocks);
    down_op->code_ = EmitMppMoeKernel(
        /*up=*/false, data.use_gelu, blocks, /*has_gate_zp=*/false,
        /*has_up_zp=*/false, has_down_zp, down_exps.scale_blocks_per_group,
        /*scale_div_1=*/1, tile64, UseMppMoePipeline());
    ctx.gpu_model_builder->AddGpuOperation(srcs, {pair_out}, std::move(down_op),
                                           "moe_down_mpp");
  } else if (g.cfg.kernels.wave_down) {
    auto down_op = std::make_unique<FixedWorkgroupOp>(
        ml_drift::int3(hidden_size, max_tiles, 1), ml_drift::int3(128, 1, 1));
    down_op->AddSrcTensor("hidden", exp_hidden.tensor_desc);
    down_op->AddSrcTensor("order", order.tensor_desc);
    down_op->AddSrcTensor("tiles", tiles.tensor_desc);
    down_op->AddSrcTensor("down_w", down_exps.weight_handle.tensor_desc);
    down_op->AddSrcTensor("down_s", down_exps.scale_handle->tensor_desc);
    down_op->AddDstTensor("out", pair_out.tensor_desc);
    down_op->args_.AddInt("n_rows", hidden_size);
    down_op->args_.AddInt("w_stride", moe_inter / 32);
    std::string code = absl::StrCat(
        "#pragma OPENCL EXTENSION ucl_wave_matrix: enable\n"
        "MAIN_FUNCTION($0) {\n"
        "  args.hidden.SetBatchRef(0);\n",
        EmitWaveMoeBody(
            tile, wave_ch, moe_inter,
            {{"down_w", "down_s", down_exps.scale_blocks_per_group}},
            absl::StrCat("ucl::Convert<float4>(args.hidden.Read("
                         "tok_t[j], tok_k[j], c * ",
                         wave_ch / 4, " + i % ", wave_ch / 4, "))")),
        EmitWaveMoeStore(tile, 0), "  for (int i = tid; i < ", tile * 32,
        "; i += 128) {\n"
        "    int j = i / 32;\n"
        "    int sl = i % 32;\n"
        "    if (j < count) {\n"
        "      float4 res = ost4[j * 32 + sl];\n"
        "      { args.out::type lrt_wv = ucl::Convert<args.out::type>(res); "
        "args.out.Write(lrt_wv, tok_t[j], tok_k[j], row_base / 4 + sl); }\n"
        "    }\n"
        "  }\n"
        "}\n");
    down_op->code_ = std::move(code);
    ctx.gpu_model_builder->AddGpuOperation(
        {exp_hidden, order, tiles, down_exps.weight_handle,
         *down_exps.scale_handle},
        {pair_out}, std::move(down_op), "moe_down_wave");
  } else if (g.cfg.tiled_int4) {
    auto down_op = std::make_unique<FixedWorkgroupOp>(
        ml_drift::int3((hidden_size / 128) * 128, max_tiles, 1),
        ml_drift::int3(128, 1, 1));
    down_op->AddSrcTensor("hidden", exp_hidden.tensor_desc);
    down_op->AddSrcTensor("order", order.tensor_desc);
    down_op->AddSrcTensor("tiles", tiles.tensor_desc);
    down_op->AddSrcTensor("down_w", down_exps.weight_handle.tensor_desc);
    down_op->AddSrcTensor("down_s", down_exps.scale_handle->tensor_desc);
    down_op->AddDstTensor("out", pair_out.tensor_desc);
    down_op->args_.AddInt("n_rows", hidden_size);
    down_op->args_.AddInt("w_stride", moe_inter / 32);
    down_op->code_ = EmitCoalescedTiledGroupedMoeInt4Code(
        g.gpu_info, /*is_up=*/false, /*use_gelu=*/false, moe_inter,
        down_exps.scale_blocks_per_group);
    ctx.gpu_model_builder->AddGpuOperation(
        {exp_hidden, order, tiles, down_exps.weight_handle,
         *down_exps.scale_handle},
        {pair_out}, std::move(down_op), "moe_down_grouped");
  } else if (g.cfg.tiled_int8) {
    const int n_slices = hidden_size / 4;
    auto down_op = std::make_unique<FixedWorkgroupOp>(
        ml_drift::int3(((n_slices + 63) / 64) * 64, max_tiles, 1),
        ml_drift::int3(64, 1, 1));
    down_op->AddSrcTensor("hidden", exp_hidden.tensor_desc);
    down_op->AddSrcTensor("order", order.tensor_desc);
    down_op->AddSrcTensor("tiles", tiles.tensor_desc);
    down_op->AddSrcTensor("down_w", down_exps.weight_handle.tensor_desc);
    down_op->AddSrcTensor("down_s", down_exps.scale_handle->tensor_desc);
    down_op->AddDstTensor("out", pair_out.tensor_desc);
    down_op->args_.AddInt("n_rows", hidden_size);
    down_op->args_.AddInt("n_slices", n_slices);
    down_op->args_.AddInt("w_stride", moe_inter / 16);
    down_op->code_ = EmitFastGroupedMoeInt8Code(
        g.gpu_info, /*is_up=*/false, /*use_gelu=*/false, moe_inter,
        down_exps.mode == MoeWeightMode::kInt8Block32);
    ctx.gpu_model_builder->AddGpuOperation(
        {exp_hidden, order, tiles, down_exps.weight_handle,
         *down_exps.scale_handle},
        {pair_out}, std::move(down_op), "moe_down_grouped");
  } else {
    const int chunk = MoeGroupChunk(moe_inter, MoeGroupInputs(down_exps.mode));
    const int n_slices = hidden_size / 4;
    auto down_op = std::make_unique<FixedWorkgroupOp>(
        ml_drift::int3(((n_slices + 31) / 32) * 64, max_tiles, 1),
        ml_drift::int3(64, 1, 1));
    down_op->AddSrcTensor("hidden", exp_hidden.tensor_desc);
    down_op->AddSrcTensor("order", order.tensor_desc);
    down_op->AddSrcTensor("tiles", tiles.tensor_desc);
    down_op->AddSrcTensor("down_w", down_exps.weight_handle.tensor_desc);
    std::vector<MlDriftTensorHandle> srcs = {exp_hidden, order, tiles,
                                             down_exps.weight_handle};
    if (down_exps.scale_handle.has_value()) {
      down_op->AddSrcTensor("down_s", down_exps.scale_handle->tensor_desc);
      srcs.push_back(*down_exps.scale_handle);
    }
    down_op->AddDstTensor("out", pair_out.tensor_desc);
    down_op->args_.AddInt("n_rows", hidden_size);
    down_op->args_.AddInt("n_slices", n_slices);
    down_op->args_.AddInt("w_stride",
                          MoeWeightStride(down_exps.mode, moe_inter));
    std::string code = absl::StrCat(reqd64, "MAIN_FUNCTION($0) {\n",
                                    "  args.hidden.SetBatchRef(0);\n");
    absl::StrAppend(
        &code, EmitScalarGroupedBody(
                   down_exps.mode, moe_inter, chunk,
                   {{"down_w", "down_s", down_exps.scale_blocks_per_group}},
                   /*split_tokens=*/true,
                   absl::StrCat("ucl::Convert<float4>(args.hidden.Read("
                                "tok_t[j], tok_k[j], c * ",
                                chunk / 4, " + i % ", chunk / 4, "))")));
    absl::StrAppend(&code, "  if (s_out < args.n_slices) {\n");
    for (int j = 0; j < kMoeGroupTile / 2; ++j) {
      absl::StrAppend(&code, "    if (jb + ", j, " < count) {\n",
                      "      float4 res = ucl::Init<float4>(a0_0_", j,
                      ", a0_1_", j, ", a0_2_", j, ", a0_3_", j, ");\n",
                      "      { args.out::type lrt_wv = "
                      "ucl::Convert<args.out::type>(res); "
                      "args.out.Write(lrt_wv, tok_t[jb + ",
                      j, "], tok_k[jb + ", j, "], s_out); }\n", "    }\n");
    }
    absl::StrAppend(&code, "  }\n}\n");
    down_op->code_ = std::move(code);
    ctx.gpu_model_builder->AddGpuOperation(srcs, {pair_out}, std::move(down_op),
                                           "moe_down_grouped");
  }
  return pair_out;
}

// Returns the coalesced `moe_combine` kernel for `kDCHWBC4` / non-CC4 buffers:
// `t` (width) maps to `GetGlobalId<0>()` so 32 lanes read and write 256
// contiguous bytes (2 full cache lines), and each `float4` `sel_w` slice is
// read once for 4 slots (unrolled over `top_k`).
std::string GenerateCoalescedMoeCombineCode(const ml_drift::GpuInfo& gpu_info,
                                            int top_k, int wg_y,
                                            bool check_d_slices) {
  const int k_slices = (top_k + 3) / 4;
  std::string code;
  if (gpu_info.IsApiOpenCl()) {
    absl::StrAppend(&code, "__attribute__((reqd_work_group_size(32, ", wg_y,
                    ", 1)))\n");
  }
  absl::StrAppend(&code,
                  "MAIN_FUNCTION($0) {\n"
                  "  int t = ucl::GetGlobalId<0>();\n"
                  "  int s = ucl::GetGlobalId<1>();\n"
                  "  args.sel_w.SetBatchRef(0);\n",
                  check_d_slices
                      ? "  if (t >= args.seq_len || s >= args.d_slices) {\n"
                      : "  if (t >= args.seq_len) {\n",
                  "    return;\n"
                  "  }\n"
                  "  float4 acc = ucl::Init<float4>(0.0f);\n");
  static constexpr char kComp[] = {'x', 'y', 'z', 'w'};
  for (int ks = 0; ks < k_slices; ++ks) {
    const int k0 = ks * 4;
    absl::StrAppend(
        &code, "  {\n",
        "    float4 wv = ucl::Convert<float4>(args.sel_w.Read(t, 0, ", ks,
        "));\n");
    for (int c = 0; c < 4 && k0 + c < top_k; ++c) {
      absl::StrAppend(&code, "    acc += wv.", std::string(1, kComp[c]),
                      " * ucl::Convert<float4>(args.pair_out.Read(t, ", k0 + c,
                      ", s));\n");
    }
    absl::StrAppend(&code, "  }\n");
  }
  absl::StrAppend(
      &code,
      "  { args.out::type lrt_wv = ucl::Convert<args.out::type>(acc); "
      "args.out.Write(lrt_wv, t, 0, s); }\n"
      "}\n");
  return code;
}

// Step 4 (`moe_combine`): weighted sum of the `top_k` pair rows of every
// token into `out`. On Metal and non-CC4 OpenCL/WebGPU `kDCHWBC4` buffers, maps
// `t` (width) to `GetGlobalId<0>()` so 32 lanes read and write 256 contiguous
// bytes (2 full cache lines) and reads each `float4` `sel_w` slice once for 4
// slots.
void AddMoeCombineOp(MlDriftBuildContext& ctx,
                     const MlDriftTensorHandle& pair_out,
                     const MlDriftTensorHandle& sel_w,
                     const MlDriftTensorHandle& out, int seq_len, int top_k,
                     int hidden_size) {
  const ml_drift::GpuInfo& gpu_info = ctx.gpu_model_builder->gpu_info();
  const int d_slices = hidden_size / 4;
  const bool use_coalesced =
      seq_len >= 16 &&
      (gpu_info.IsApiMetal() ||
       (BoolFromEnv("LRT_MOE_COMBINE_COALESCED").value_or(true) &&
        !pair_out.tensor_desc.IsCC4Layout() &&
        !sel_w.tensor_desc.IsCC4Layout() && !out.tensor_desc.IsCC4Layout()));
  if (use_coalesced) {
    const int wg_y =
        (!gpu_info.IsApiMetal() && d_slices >= 4 &&
         ml_drift::IsValidWorkgroup(gpu_info, ml_drift::int3(32, 4, 1)))
            ? 4
            : 1;
    const int grid_y =
        wg_y > 1 ? ((d_slices + wg_y - 1) / wg_y) * wg_y : d_slices;
    auto comb_op = std::make_unique<FixedWorkgroupOp>(
        ml_drift::int3(((seq_len + 31) / 32) * 32, grid_y, 1),
        ml_drift::int3(32, wg_y, 1));
    comb_op->AddSrcTensor("pair_out", pair_out.tensor_desc);
    comb_op->AddSrcTensor("sel_w", sel_w.tensor_desc);
    comb_op->AddDstTensor("out", out.tensor_desc);
    comb_op->args_.AddInt("seq_len", seq_len);
    comb_op->args_.AddInt("top_k", top_k);
    if (wg_y > 1) {
      comb_op->args_.AddInt("d_slices", d_slices);
    }
    comb_op->code_ =
        GenerateCoalescedMoeCombineCode(gpu_info, top_k, wg_y, wg_y > 1);
    ctx.gpu_model_builder->AddGpuOperation({pair_out, sel_w}, {out},
                                           std::move(comb_op), "moe_combine");
    return;
  }
  const std::string reqd32 = ReqdWorkGroupSize1D(gpu_info, 32);
  auto comb_op = std::make_unique<FixedWorkgroupOp>(
      ml_drift::int3(((d_slices + 31) / 32) * 32, seq_len, 1),
      ml_drift::int3(32, 1, 1));
  comb_op->AddSrcTensor("pair_out", pair_out.tensor_desc);
  comb_op->AddSrcTensor("sel_w", sel_w.tensor_desc);
  comb_op->AddDstTensor("out", out.tensor_desc);
  comb_op->args_.AddInt("d_slices", d_slices);
  comb_op->args_.AddInt("top_k", top_k);
  std::string code = absl::StrCat(
      reqd32,
      "MAIN_FUNCTION($0) {\n"
      "  int s = ucl::GetGlobalId<0>();\n"
      "  int t = ucl::GetGlobalId<1>();\n"
      "  args.sel_w.SetBatchRef(0);\n"
      "  if (s >= args.d_slices) {\n"
      "    return;\n"
      "  }\n"
      "  float4 acc = ucl::Init<float4>(0.0f);\n"
      "  for (int k = 0; k < args.top_k; ++k) {\n"
      "    float4 wv = ucl::Convert<float4>(args.sel_w.Read(t, 0, k / 4));\n"
      "    int kc = k % 4;\n"
      "    float wk = wv.w;\n"
      "    if (kc == 0) {\n"
      "      wk = wv.x;\n"
      "    } else if (kc == 1) {\n"
      "      wk = wv.y;\n"
      "    } else if (kc == 2) {\n"
      "      wk = wv.z;\n"
      "    }\n"
      "    acc += wk * ucl::Convert<float4>(args.pair_out.Read(t, k, s));\n"
      "  }\n"
      "  { args.out::type lrt_wv = ucl::Convert<args.out::type>(acc); "
      "args.out.Write(lrt_wv, t, 0, s); }\n"
      "}\n");
  comb_op->code_ = std::move(code);
  ctx.gpu_model_builder->AddGpuOperation({pair_out, sel_w}, {out},
                                         std::move(comb_op), "moe_combine");
}

// Adds the token-grouped expert kernels for `seq_len` tokens (batch 1):
//   1. `moe_group_tokens`: one workgroup buckets the (token, slot) pairs of
//      `sel_idx` by expert into `order` (via atomic scatter on Metal/OpenCL,
//      stable ascending pair order on the fallback path) and emits `tiles` of
//      up to `tile` pairs of one expert.
//   2. `moe_up_swiglu_grouped` (`moe_up_swiglu_wave` with SIMD-group matrices
//      on Apple GPUs): per (tile, 128 output rows), gate / up rows are
//      dequantized once and applied to every pair of the tile (staged through
//      local memory), instead of once per (token, slot) as in the GEMV kernel.
//   3. `moe_down_grouped` (`moe_down_wave`): the same for the down projection
//      into per-pair rows.
//   4. `moe_combine`: weighted sum of the `top_k` pair rows of every token.
void AddGroupedMoeExperts(
    MlDriftBuildContext& ctx, const SparseMoeGatedMlpOperation& data,
    const MlDriftTensorHandle& input, const MlDriftTensorHandle& sel_idx,
    const MlDriftTensorHandle& sel_w, const MlDriftTensorHandle& exp_hidden,
    const MoeConstantWeightHandles& gate_exps,
    const MoeConstantWeightHandles& up_exps,
    const MoeConstantWeightHandles& down_exps, const MlDriftTensorHandle& out,
    int seq_len, int num_experts, int top_k, int hidden_size, int moe_inter) {
  const ml_drift::GpuInfo& gpu_info = ctx.gpu_model_builder->gpu_info();
  const int num_pairs = seq_len * top_k;
  const GroupedMoeConfig cfg =
      SelectGroupedMoeConfig(gpu_info, gate_exps, up_exps, down_exps, num_pairs,
                             num_experts, hidden_size, moe_inter);
  const int max_tiles = cfg.max_tiles;
  ml_drift::TensorDescriptor order_desc = ml_drift::CreateHwcTensorDescriptor(
      ml_drift::DataType::kInt32, ml_drift::TensorStorageType::kBuffer,
      ml_drift::HWC(1, num_pairs, 4));
  MlDriftTensorHandle order = ctx.gpu_model_builder->AddTensor(order_desc);
  ml_drift::TensorDescriptor tiles_desc = ml_drift::CreateHwcTensorDescriptor(
      ml_drift::DataType::kInt32, ml_drift::TensorStorageType::kBuffer,
      ml_drift::HWC(1, max_tiles, 4));
  MlDriftTensorHandle tiles = ctx.gpu_model_builder->AddTensor(tiles_desc);

  AddMoeGroupTokensOp(ctx, sel_idx, order, tiles, seq_len, top_k, num_experts,
                      cfg.kernels.tile, max_tiles);

  const ml_drift::DataType float_type = input.tensor_desc.GetDataType();
  auto coal_sd_ok = [](int sd) {
    return sd == 1 || sd == 2 || sd == 4 || sd == 8;
  };
  const bool use_coal128 =
      cfg.kernels.mpp && SelectMppMoeMode() == MppMoeMode::kCoal128 &&
      float_type == ml_drift::DataType::kFloat16 &&
      (hidden_size / 32) % 4 == 0 && (moe_inter / 32) % 4 == 0 &&
      hidden_size % 128 == 0 && moe_inter % 64 == 0 &&
      int64_t{num_pairs} + 64 <=
          std::numeric_limits<int>::max() / std::max(hidden_size, moe_inter) &&
      coal_sd_ok(gate_exps.scale_blocks_per_group) &&
      coal_sd_ok(up_exps.scale_blocks_per_group) &&
      coal_sd_ok(down_exps.scale_blocks_per_group);

  MlDriftTensorHandle up_input = input;
  MlDriftTensorHandle up_exp_hidden = exp_hidden;
  if (use_coal128) {
    const int a_rows = num_pairs + 64;
    const int d_slices = hidden_size / 4;
    ml_drift::TensorDescriptor x_grp_desc(ml_drift::DataType::kFloat16,
                                          ml_drift::TensorStorageType::kBuffer,
                                          ml_drift::Layout::kLinear);
    x_grp_desc.SetBHWCShape(ml_drift::BHWC(1, 1, 1, a_rows * hidden_size));
    up_input = ctx.gpu_model_builder->AddTensor(x_grp_desc);

    auto gather_op = std::make_unique<FixedWorkgroupOp>(
        ml_drift::int3(256, a_rows, 1), ml_drift::int3(256, 1, 1));
    gather_op->AddSrcTensor("x", input.tensor_desc);
    gather_op->AddSrcTensor("order", order.tensor_desc);
    gather_op->AddDstTensor("x_grouped", up_input.tensor_desc);
    gather_op->args_.AddInt("num_pairs", num_pairs);
    gather_op->args_.AddInt("d_slices", d_slices);
    gather_op->code_ = R"(MAIN_FUNCTION($0) {
  int tid = ucl::GetLocalId<0>();
  int pair = ucl::GetGroupId<1>();
  device half4* dst4 = reinterpret_cast<device half4*>(args.x_grouped.GetHandle());
  int base = pair * args.d_slices;
  if (pair >= args.num_pairs) {
    for (int s = tid * 2; s < args.d_slices; s += 512) {
      dst4[base + s] = half4(0.0h);
      if (s + 1 < args.d_slices) dst4[base + s + 1] = half4(0.0h);
    }
    return;
  }
  int4 ov = args.order.Read(pair, 0, 0);
  int at = ov.y;
  for (int s = tid * 2; s < args.d_slices; s += 512) {
    half4 v0 = ucl::Convert<half4>(args.x.Read(at, 0, s));
    half4 v1 = (s + 1 < args.d_slices) ? ucl::Convert<half4>(args.x.Read(at, 0, s + 1)) : half4(0.0h);
    dst4[base + s] = v0;
    if (s + 1 < args.d_slices) dst4[base + s + 1] = v1;
  }
}
)";
    ctx.gpu_model_builder->AddGpuOperation(
        {input, order}, {up_input}, std::move(gather_op), "moe_gather_x");

    ml_drift::TensorDescriptor hidden_grp_desc(
        ml_drift::DataType::kFloat16, ml_drift::TensorStorageType::kBuffer,
        ml_drift::Layout::kLinear);
    hidden_grp_desc.SetBHWCShape(ml_drift::BHWC(1, 1, 1, a_rows * moe_inter));
    up_exp_hidden = ctx.gpu_model_builder->AddTensor(hidden_grp_desc);
  }

  const GroupedMoeLowering g{ctx,   data,        gpu_info,  float_type, seq_len,
                             top_k, hidden_size, moe_inter, cfg,        order,
                             tiles, use_coal128, num_pairs};
  AddGroupedMoeUpOp(g, up_input, gate_exps, up_exps, up_exp_hidden);
  const MlDriftTensorHandle pair_out =
      AddGroupedMoeDownOp(g, up_exp_hidden, down_exps);
  AddMoeCombineOp(ctx, pair_out, sel_w, out, seq_len, top_k, hidden_size);
}

// Inputs, intermediate tensors, and dimensions shared by the GPU kernels of
// one `SparseMoeGatedMlpOperation` (see `ToMlDrift`).
struct SparseMoeLowering {
  MlDriftBuildContext& ctx;
  const SparseMoeGatedMlpOperation& data;
  const ml_drift::GpuInfo& gpu_info;
  ml_drift::DataType float_type;
  int batch;
  int seq_len;
  int hidden_size;
  int moe_inter;
  int num_experts;
  int top_k;
  int d_slices;
  int inter_slices;
  int k_slices;
  int k_padded4;
  MlDriftTensorHandle input;
  MlDriftTensorHandle router_input;
  MlDriftTensorHandle out;
  // `[batch, 1, seq_len, k_padded4]` selected expert indices / weights.
  MlDriftTensorHandle sel_idx;
  MlDriftTensorHandle sel_w;
  // `[batch, top_k, seq_len, moe_inter]` activated expert hidden rows.
  MlDriftTensorHandle exp_hidden;
  MoeConstantWeightHandles router_w;
  MoeConstantWeightHandles gate_exps;
  MoeConstantWeightHandles up_exps;
  MoeConstantWeightHandles down_exps;
  std::optional<MlDriftTensorHandle> expert_bias_handle;
  std::optional<MlDriftTensorHandle> per_expert_scale_handle;
  // Whether `AddMoeRouterGemvOp` computes the router logits
  // (`num_experts % 4 == 0`), whether it uses the 1-expert-per-WG scalar
  // layout (`BHWC(batch, num_experts, seq_len, 1)`), and the logits it writes.
  bool parallel_router;
  bool scalar_router_logits = false;
  std::optional<MlDriftTensorHandle> router_logits;
};

// Returns the Apple M5+ Metal 4 MPP router kernel: each 128-thread workgroup
// computes a `32 tokens x 64 experts` logits tile with
// `mpp::tensor_ops::matmul2d` over `k_blocks` 32-channel blocks, staging the
// FP16 activations and FP32 router weights as `half` operands (MPP `matmul2d`
// tiles here take `half` inputs) in 12 KiB of double-buffered threadgroup
// memory, and accumulating in FP32.
std::string GenerateMetalMppRouterCode(int k_blocks) {
  return absl::StrCat(
      R"(#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
MAIN_FUNCTION($0) {
  int tid = ucl::GetLocalId<0>();
  int e_tile = ucl::GetGroupId<0>();
  int linear_tb = ucl::GetGroupId<1>();
  int tb = linear_tb / args.logits.Batch();
  int B = linear_tb % args.logits.Batch();
  args.logits.SetBatchRef(B);
  int t0 = tb * 32;
  int e0 = e_tile * 64;
  // 12 KiB double-buffered staging (`a_loc[2][32*32]` 4 KiB + `w_loc[2][64*32]`
  // 8 KiB), aliased with post-loop FP32 accumulator `tmp[32*64]` (8 KiB).
  threadgroup float tmp[32 * 96] __attribute__((aligned(16)));
  threadgroup half* a_loc0 = (threadgroup half*)tmp;
  threadgroup half* a_loc1 = a_loc0 + 32 * 32;
  threadgroup half* w_loc0 = a_loc1 + 32 * 32;
  threadgroup half* w_loc1 = w_loc0 + 64 * 32;
  threadgroup half4* a_loc0_4 = (threadgroup half4*)a_loc0;
  threadgroup half4* a_loc1_4 = (threadgroup half4*)a_loc1;
  threadgroup half4* w_loc0_4 = (threadgroup half4*)w_loc0;
  threadgroup half4* w_loc1_4 = (threadgroup half4*)w_loc1;
  threadgroup float4* tmp4 = (threadgroup float4*)tmp;
  auto a_tile0 = tensor(a_loc0, dextents<int, 2>(32, 32));
  auto a_tile1 = tensor(a_loc1, dextents<int, 2>(32, 32));
  auto b_tile0 = tensor(w_loc0, dextents<int, 2>(32, 64));
  auto b_tile1 = tensor(w_loc1, dextents<int, 2>(32, 64));
  constexpr auto matmul_desc = mpp::tensor_ops::matmul2d_descriptor(32, 64, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<matmul_desc, execution_simdgroups<4>> matmul_op;
  auto c_tile = matmul_op.get_destination_cooperative_tensor<decltype(a_tile0), decltype(b_tile0), float>();
  #pragma unroll_full
  for (uint16_t i = 0; i < c_tile.get_capacity(); ++i) {
    if (c_tile.is_valid_element(i)) c_tile[i] = 0;
  }
  int am = tid >> 2;
  int aq = tid & 3;
  int t_m = t0 + am;
  bool valid_m = (t_m < args.seq_len);
  int w_row = tid >> 1;
  int w_half = tid & 1;
  int w_base = (e0 + w_row) * args.d_slices + w_half * 4;
  int buf = 0;
  for (int blk = 0; blk < )",
      k_blocks, R"(; ++blk) {
    int s_base = blk * 8;
    threadgroup half4* a_dst4 = (buf == 0) ? a_loc0_4 : a_loc1_4;
    threadgroup half4* w_dst4 = (buf == 0) ? w_loc0_4 : w_loc1_4;
    half4 x0 = half4(0.0h), x1 = half4(0.0h);
    if (valid_m) {
      x0 = ucl::Convert<half4>(args.x.Read(t_m, B, s_base + aq * 2));
      x1 = ucl::Convert<half4>(args.x.Read(t_m, B, s_base + aq * 2 + 1));
    }
    a_dst4[am * 8 + aq * 2] = x0;
    a_dst4[am * 8 + aq * 2 + 1] = x1;
    int w_off = w_base + s_base;
    int dst_w = w_row * 8 + w_half * 4;
    w_dst4[dst_w + 0] = half4(ucl::Convert<float4>(args.router_w.Read(w_off + 0)));
    w_dst4[dst_w + 1] = half4(ucl::Convert<float4>(args.router_w.Read(w_off + 1)));
    w_dst4[dst_w + 2] = half4(ucl::Convert<float4>(args.router_w.Read(w_off + 2)));
    w_dst4[dst_w + 3] = half4(ucl::Convert<float4>(args.router_w.Read(w_off + 3)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (buf == 0) {
      matmul_op.run(a_tile0, b_tile0, c_tile);
    } else {
      matmul_op.run(a_tile1, b_tile1, c_tile);
    }
    buf ^= 1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto c_local = tensor(tmp, dextents<int, 2>(64, 32));
  c_tile.store(c_local);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int e0_slice = e0 >> 2;
  for (int i = tid; i < 512; i += 128) {
    int m = i >> 4;
    int sl = i & 15;
    int t_out = t0 + m;
    if (t_out < args.seq_len) {
      float4 r = tmp4[m * 16 + sl];
      { args.logits::type lrt_wv = ucl::Convert<args.logits::type>(r); args.logits.Write(lrt_wv, t_out, 0, e0_slice + sl); }
    }
  }
}
)");
}

// Adds the scalar 1-expert-per-workgroup router GEMV (`num_experts` 32-thread
// workgroups, `logits` layout `[B, num_experts, seq_len, 1]`) for short decode
// and speculative-verify batches (`seq_len = 1..5`). Sharing each `router_w`
// load across `seq_len` tokens cuts weight reads `seq_len`x and eliminates
// barriers and threadgroup memory on exact Wave32 GPUs.
//
// Example generated kernel (`seq_len = 1`, even `d_slices`, exact Wave32):
//   MAIN_FUNCTION($0) {
//     int lane = ucl::GetLocalId<0>();
//     int e = ucl::GetGroupId<0>();
//     int B = ucl::GetGroupId<1>();
//     args.logits.SetBatchRef(B);
//     int row_base = e * args.d_slices;
//     float p0 = 0.0f;
//     for (int s = lane * 2; s < args.d_slices; s += 64) {
//       float4 wv0 = ucl::Convert<float4>(args.router_w.Read(row_base + s));
//       float4 wv1 = ucl::Convert<float4>(args.router_w.Read(row_base + s +
//       1)); p0 += dot(ucl::Convert<float4>(args.x.Read(0, B, s)), wv0) +
//             dot(ucl::Convert<float4>(args.x.Read(0, B, s + 1)), wv1);
//     }
//     p0 += ucl::WaveShuffleXor(p0, 16u); ... // 8u, 4u, 2u, 1u
//     if (lane == 0) { args.logits.Write(ucl::Init<float4>(p0,0,0,0), 0, e, 0);
//     }
//   }
void AddScalarDecodeRouterGemvOp(SparseMoeLowering& m) {
  MlDriftBuildContext& ctx = m.ctx;
  const ml_drift::GpuInfo& gpu_info = m.gpu_info;
  const int batch = m.batch;
  const int seq_len = m.seq_len;
  const int num_experts = m.num_experts;
  const int d_slices = m.d_slices;

  m.scalar_router_logits = true;
  ml_drift::TensorDescriptor logits_desc = CreateBhwcTensorDescriptor(
      ml_drift::DataType::kFloat32, ml_drift::TensorStorageType::kBuffer,
      ml_drift::BHWC(batch, num_experts, seq_len, 1));
  m.router_logits = ctx.gpu_model_builder->AddTensor(logits_desc);
  auto gemv_op = std::make_unique<FixedWorkgroupOp>(
      ml_drift::int3(num_experts * 32, batch, 1), ml_drift::int3(32, 1, 1));
  gemv_op->AddSrcTensor("x", m.router_input.tensor_desc);
  gemv_op->AddSrcTensor("router_w", m.router_w.weight_handle.tensor_desc);
  gemv_op->AddDstTensor("logits", m.router_logits->tensor_desc);
  gemv_op->args_.AddInt("d_slices", d_slices);

  const bool wave_router = SupportsExactWave32Shuffle(gpu_info);
  std::string gemv_code;
  if (wave_router) {
    gemv_code = "#pragma OPENCL EXTENSION ucl_wave_simd: enable\n";
  }
  if (gpu_info.IsApiOpenCl()) {
    absl::StrAppend(&gemv_code,
                    "__attribute__((reqd_work_group_size(32, 1, 1)))\n");
  }
  absl::StrAppend(&gemv_code,
                  "MAIN_FUNCTION($0) {\n"
                  "  int lane = ucl::GetLocalId<0>();\n"
                  "  int e = ucl::GetGroupId<0>();\n"
                  "  int B = ucl::GetGroupId<1>();\n"
                  "  args.logits.SetBatchRef(B);\n"
                  "  int row_base = e * args.d_slices;\n");
  for (int j = 0; j < seq_len; ++j) {
    absl::StrAppend(&gemv_code, "  float p", j, " = 0.0f;\n");
  }
  if (d_slices % 2 == 0) {
    absl::StrAppend(
        &gemv_code,
        "  for (int s = lane * 2; s < args.d_slices; s += 64) {\n"
        "    float4 wv0 = "
        "ucl::Convert<float4>(args.router_w.Read(row_base + s));\n"
        "    float4 wv1 = "
        "ucl::Convert<float4>(args.router_w.Read(row_base + s + 1));\n");
    for (int j = 0; j < seq_len; ++j) {
      absl::StrAppend(&gemv_code, "    p", j,
                      " += dot(ucl::Convert<float4>(args.x.Read(", j,
                      ", B, s)), wv0) +\n"
                      "        dot(ucl::Convert<float4>(args.x.Read(",
                      j, ", B, s + 1)), wv1);\n");
    }
    absl::StrAppend(&gemv_code, "  }\n");
  } else {
    absl::StrAppend(
        &gemv_code,
        "  for (int s = lane; s < args.d_slices; s += 32) {\n"
        "    float4 wv = "
        "ucl::Convert<float4>(args.router_w.Read(row_base + s));\n");
    for (int j = 0; j < seq_len; ++j) {
      absl::StrAppend(&gemv_code, "    p", j,
                      " += dot(ucl::Convert<float4>(args.x.Read(", j,
                      ", B, s)), wv);\n");
    }
    absl::StrAppend(&gemv_code, "  }\n");
  }
  if (wave_router) {
    for (int j = 0; j < seq_len; ++j) {
      for (int stride : {16, 8, 4, 2, 1}) {
        absl::StrAppend(&gemv_code, "  p", j, " += ucl::WaveShuffleXor(p", j,
                        ", ", stride, "u);\n");
      }
    }
    absl::StrAppend(&gemv_code, "  if (lane == 0) {\n");
    for (int j = 0; j < seq_len; ++j) {
      absl::StrAppend(&gemv_code,
                      "    { args.logits::type lrt_wv = "
                      "ucl::Convert<args.logits::type>(ucl::Init<float4>(p",
                      j, ", 0.0f, 0.0f, 0.0f)); args.logits.Write(lrt_wv, ", j,
                      ", e, 0); }\n");
    }
    absl::StrAppend(&gemv_code, "  }\n}\n");
    ResolveWaveSimd(gpu_info, &gemv_code);
  } else {
    absl::StrAppend(&gemv_code, "  __local float red[", seq_len * 32, "];\n");
    for (int j = 0; j < seq_len; ++j) {
      absl::StrAppend(&gemv_code, "  red[", j * 32, " + lane] = p", j, ";\n");
    }
    absl::StrAppend(&gemv_code,
                    "  ucl::SyncThreads<WorkGroup, Local>();\n"
                    "  for (int stride = 16; stride > 0; stride >>= 1) {\n"
                    "    if (lane < stride) {\n");
    for (int j = 0; j < seq_len; ++j) {
      absl::StrAppend(&gemv_code, "      red[", j * 32, " + lane] += red[",
                      j * 32, " + lane + stride];\n");
    }
    absl::StrAppend(&gemv_code,
                    "    }\n"
                    "    ucl::SyncThreads<WorkGroup, Local>();\n"
                    "  }\n"
                    "  if (lane == 0) {\n");
    for (int j = 0; j < seq_len; ++j) {
      absl::StrAppend(&gemv_code,
                      "    { args.logits::type lrt_wv = "
                      "ucl::Convert<args.logits::type>("
                      "ucl::Init<float4>(red[",
                      j * 32,
                      "], 0.0f, 0.0f, 0.0f)); args.logits.Write(lrt_wv, ", j,
                      ", e, 0); }\n");
    }
    absl::StrAppend(&gemv_code, "  }\n}\n");
  }
  gemv_op->code_ = std::move(gemv_code);
  ctx.gpu_model_builder->AddGpuOperation(
      {m.router_input, m.router_w.weight_handle}, {*m.router_logits},
      std::move(gemv_op), "moe_router_gemv");
}

// Exact FP32 shared-memory tiled router GEMM (`32 tokens x 64 experts x 32
// channels` per 128-thread workgroup, `4 tokens x 4 experts` register tile per
// thread, 12 KiB `__local` memory, `ws[(k*4+n)*16+s]` bank-conflict-free for
// inner-loop reads; staging stores have an 8-way conflict once per 32
// channels).
// Preserves exact FP32 router weights and FP32 accumulation (matching single-
// token decode `moe_router_gemv`) while cutting redundant `router_w` reads 4x
// and `x` reads 16x for prefill (`seq_len >= 32`).
std::string GenerateTiledMoeRouterCode(const ml_drift::GpuInfo& gpu_info,
                                       int k_blocks) {
  return absl::StrCat(
      ReqdWorkGroupSize1D(gpu_info, 128),
      "MAIN_FUNCTION($0) {\n"
      "  int tid = ucl::GetLocalId<0>();\n"
      "  int e_tile = ucl::GetGroupId<0>();\n"
      "  int linear_tb = ucl::GetGroupId<1>();\n"
      "  int tb = linear_tb / args.logits.Batch();\n"
      "  int B = linear_tb % args.logits.Batch();\n"
      "  args.logits.SetBatchRef(B);\n"
      "  int t0 = tb * 32;\n"
      "  int e0 = e_tile * 64;\n"
      "  __local float4 xs[256];\n"
      "  __local float4 ws[512];\n"
      "  int tx = tid & 15;\n"
      "  int ty = tid >> 4;\n"
      "  int wk = tid & 7;\n"
      "  int wr_base = tid >> 3;\n"
      "  float4 acc0 = ucl::Init<float4>(0.0f);\n"
      "  float4 acc1 = ucl::Init<float4>(0.0f);\n"
      "  float4 acc2 = ucl::Init<float4>(0.0f);\n"
      "  float4 acc3 = ucl::Init<float4>(0.0f);\n"
      "  for (int blk = 0; blk < ",
      k_blocks,
      "; ++blk) {\n"
      "    int k0 = blk * 8;\n"
      "    {\n"
      "      int idx0 = tid;\n"
      "      int m0 = idx0 >> 3;\n"
      "      int tm0 = t0 + m0;\n"
      "      float4 xv0 = ucl::Init<float4>(0.0f);\n"
      "      if (tm0 < args.seq_len) {\n"
      "        xv0 = ucl::Convert<float4>(args.x.Read(tm0, B, k0 + (idx0 & "
      "7)));\n"
      "      }\n"
      "      xs[idx0] = xv0;\n"
      "      int idx1 = tid + 128;\n"
      "      int m1 = idx1 >> 3;\n"
      "      int tm1 = t0 + m1;\n"
      "      float4 xv1 = ucl::Init<float4>(0.0f);\n"
      "      if (tm1 < args.seq_len) {\n"
      "        xv1 = ucl::Convert<float4>(args.x.Read(tm1, B, k0 + (idx1 & "
      "7)));\n"
      "      }\n"
      "      xs[idx1] = xv1;\n"
      "    }\n"
      "    for (int i = 0; i < 4; ++i) {\n"
      "      int r = wr_base + i * 16;\n"
      "      int e_row = e0 + r;\n"
      "      int s = r >> 2;\n"
      "      int n = r & 3;\n"
      "      float4 wv = ucl::Init<float4>(0.0f);\n"
      "      if (e_row < args.num_experts) {\n"
      "        wv = ucl::Convert<float4>(args.router_w.Read(e_row * "
      "args.d_slices + k0 + wk));\n"
      "      }\n"
      "      ws[(wk * 4 + n) * 16 + s] = wv;\n"
      "    }\n"
      "    ucl::SyncThreads<WorkGroup, Local>();\n"
      "    int xbase = ty * 32;\n"
      "    for (int k = 0; k < 8; ++k) {\n"
      "      float4 x0 = xs[xbase + 0 + k];\n"
      "      float4 x1 = xs[xbase + 8 + k];\n"
      "      float4 x2 = xs[xbase + 16 + k];\n"
      "      float4 x3 = xs[xbase + 24 + k];\n"
      "      int wbase = k * 64 + tx;\n"
      "      float4 w0 = ws[wbase + 0];\n"
      "      float4 w1 = ws[wbase + 16];\n"
      "      float4 w2 = ws[wbase + 32];\n"
      "      float4 w3 = ws[wbase + 48];\n"
      "      acc0 += ucl::Init<float4>(dot(x0, w0), dot(x0, w1), dot(x0, w2), "
      "dot(x0, w3));\n"
      "      acc1 += ucl::Init<float4>(dot(x1, w0), dot(x1, w1), dot(x1, w2), "
      "dot(x1, w3));\n"
      "      acc2 += ucl::Init<float4>(dot(x2, w0), dot(x2, w1), dot(x2, w2), "
      "dot(x2, w3));\n"
      "      acc3 += ucl::Init<float4>(dot(x3, w0), dot(x3, w1), dot(x3, w2), "
      "dot(x3, w3));\n"
      "    }\n"
      "    ucl::SyncThreads<WorkGroup, Local>();\n"
      "  }\n"
      "  int e_slice = e_tile * 16 + tx;\n"
      "  if (e_slice < args.e_slices) {\n"
      "    if (t0 + ty * 4 + 0 < args.seq_len) {\n"
      "      args.logits::type lrt_wv = "
      "ucl::Convert<args.logits::type>(acc0);\n"
      "      args.logits.Write(lrt_wv, t0 + ty * 4 + 0, 0, e_slice);\n"
      "    }\n"
      "    if (t0 + ty * 4 + 1 < args.seq_len) {\n"
      "      args.logits::type lrt_wv = "
      "ucl::Convert<args.logits::type>(acc1);\n"
      "      args.logits.Write(lrt_wv, t0 + ty * 4 + 1, 0, e_slice);\n"
      "    }\n"
      "    if (t0 + ty * 4 + 2 < args.seq_len) {\n"
      "      args.logits::type lrt_wv = "
      "ucl::Convert<args.logits::type>(acc2);\n"
      "      args.logits.Write(lrt_wv, t0 + ty * 4 + 2, 0, e_slice);\n"
      "    }\n"
      "    if (t0 + ty * 4 + 3 < args.seq_len) {\n"
      "      args.logits::type lrt_wv = "
      "ucl::Convert<args.logits::type>(acc3);\n"
      "      args.logits.Write(lrt_wv, t0 + ty * 4 + 3, 0, e_slice);\n"
      "    }\n"
      "  }\n"
      "}\n");
}

// --------------------------------------------------------------------------
// Kernel 1a (when `num_experts % 4 == 0`): parallel FP32 router GEMV over
// many workgroups, so the router no longer runs on a single workgroup per
// token (which bounded decode latency by one GPU core for 256 experts).
// --------------------------------------------------------------------------
void AddMoeRouterGemvOp(SparseMoeLowering& m) {
  MlDriftBuildContext& ctx = m.ctx;
  const ml_drift::GpuInfo& gpu_info = m.gpu_info;
  const int batch = m.batch;
  const int seq_len = m.seq_len;
  const int num_experts = m.num_experts;
  const int d_slices = m.d_slices;
  const MlDriftTensorHandle& router_input = m.router_input;
  const MoeConstantWeightHandles& router_w = m.router_w;
  std::optional<MlDriftTensorHandle>& router_logits = m.router_logits;

  const bool use_scalar_router = [&]() {
    if (seq_len < 1 || seq_len > 5) return false;
    const char* env = std::getenv("LRT_ROUTER_GEMV_SCALAR");
    return env == nullptr || absl::string_view(env) != "0";
  }();
  if (use_scalar_router) {
    AddScalarDecodeRouterGemvOp(m);
    return;
  }

  ml_drift::TensorDescriptor logits_desc = CreateBhwcTensorDescriptor(
      ml_drift::DataType::kFloat32, ml_drift::TensorStorageType::kBuffer,
      ml_drift::BHWC(batch, 1, seq_len, num_experts));
  router_logits = ctx.gpu_model_builder->AddTensor(logits_desc);

  // On Apple M5+ Metal 4 MPP prefill (`seq_len >= 32`, FP16 activations), run
  // the router matmul on the neural accelerators (`32 tokens x 64 experts`,
  // double-buffered 12 KiB staging) instead of the scalar `router_tokens=8`
  // GEMV. Inputs and router weights are staged as FP16 `half` operands with
  // FP32 accumulation, so prefill logits can differ from the FP32-weight
  // decode GEMV by FP16 weight rounding. Top-k selection is discontinuous and
  // prefill-vs-decode routing agreement has not been measured yet, so this is
  // opt-in (`LRT_MOE_ROUTER_MPP=1`).
  const bool use_mpp_router = [&] {
    if (!gpu_info.IsApiMetal() || !gpu_info.IsApple() ||
        gpu_info.apple_info.gpu_family <
            ::ml_drift::AppleInfo::Family::kApple10 ||
        !gpu_info.metal_info.IsMslVersionEqualOrHigher(4, 0) ||
        gpu_info.metal_info.has_bugs_with_mpp) {
      return false;
    }
    if (seq_len < 32 || num_experts % 64 != 0 || d_slices % 8 != 0 ||
        router_input.tensor_desc.GetDataType() !=
            ml_drift::DataType::kFloat16) {
      return false;
    }
    const char* env = std::getenv("LRT_MOE_ROUTER_MPP");
    return env != nullptr && absl::string_view(env) == "1";
  }();
  if (use_mpp_router) {
    const int token_tiles = (seq_len + 31) / 32;
    const int k_blocks = d_slices / 8;
    auto mpp_op = std::make_unique<FixedWorkgroupOp>(
        ml_drift::int3((num_experts / 64) * 128, token_tiles * batch, 1),
        ml_drift::int3(128, 1, 1));
    mpp_op->AddSrcTensor("x", router_input.tensor_desc);
    mpp_op->AddSrcTensor("router_w", router_w.weight_handle.tensor_desc);
    mpp_op->AddDstTensor("logits", router_logits->tensor_desc);
    mpp_op->args_.AddInt("d_slices", d_slices);
    mpp_op->args_.AddInt("seq_len", seq_len);
    mpp_op->code_ = GenerateMetalMppRouterCode(k_blocks);
    ctx.gpu_model_builder->AddGpuOperation(
        {router_input, router_w.weight_handle}, {*router_logits},
        std::move(mpp_op), "moe_router_mpp");
    return;
  }
  const bool use_tiled_router = [&] {
    if (seq_len < 32 || num_experts < 32 || num_experts % 4 != 0 ||
        d_slices % 8 != 0) {
      return false;
    }
    const char* env = std::getenv("LRT_MOE_ROUTER_TILED");
    return env == nullptr || absl::string_view(env) != "0";
  }();
  if (use_tiled_router) {
    const int expert_tiles = (num_experts + 63) / 64;
    const int token_tiles = (seq_len + 31) / 32;
    const int k_blocks = d_slices / 8;
    auto gemm_op = std::make_unique<FixedWorkgroupOp>(
        ml_drift::int3(expert_tiles * 128, token_tiles * batch, 1),
        ml_drift::int3(128, 1, 1));
    gemm_op->AddSrcTensor("x", router_input.tensor_desc);
    gemm_op->AddSrcTensor("router_w", router_w.weight_handle.tensor_desc);
    gemm_op->AddDstTensor("logits", router_logits->tensor_desc);
    gemm_op->args_.AddInt("d_slices", d_slices);
    gemm_op->args_.AddInt("seq_len", seq_len);
    gemm_op->args_.AddInt("num_experts", num_experts);
    gemm_op->args_.AddInt("e_slices", num_experts / 4);
    gemm_op->code_ = GenerateTiledMoeRouterCode(gpu_info, k_blocks);
    ctx.gpu_model_builder->AddGpuOperation(
        {router_input, router_w.weight_handle}, {*router_logits},
        std::move(gemm_op), "moe_router_gemm");
    return;
  }
  // 128-thread workgroups: 32 lanes per expert row, 4 experts, and up to
  // `router_tokens` tokens sharing every router weight read (covering MTP
  // verify `seq_len = 2..4` as well as small prefills).
  const int router_tokens = seq_len >= 8 ? 8 : (seq_len >= 2 ? seq_len : 1);
  const int token_blocks = (seq_len + router_tokens - 1) / router_tokens;
  auto gemv_op = std::make_unique<FixedWorkgroupOp>(
      ml_drift::int3((num_experts / 4) * 128, token_blocks * batch, 1),
      ml_drift::int3(128, 1, 1));
  gemv_op->AddSrcTensor("x", router_input.tensor_desc);
  gemv_op->AddSrcTensor("router_w", router_w.weight_handle.tensor_desc);
  gemv_op->AddDstTensor("logits", router_logits->tensor_desc);
  gemv_op->args_.AddInt("d_slices", d_slices);
  gemv_op->args_.AddInt("seq_len", seq_len);
  const bool wave_router = SupportsExactWave32Shuffle(gpu_info);
  std::string gemv_code;
  if (wave_router) {
    gemv_code = "#pragma OPENCL EXTENSION ucl_wave_simd: enable\n";
  }
  if (gpu_info.IsApiOpenCl()) {
    absl::StrAppend(&gemv_code,
                    "__attribute__((reqd_work_group_size(128, 1, 1)))\n");
  }
  absl::StrAppend(&gemv_code,
                  "MAIN_FUNCTION($0) {\n"
                  "  int tid = ucl::GetLocalId<0>();\n"
                  "  int sub = tid / 32;\n"
                  "  int lane = tid % 32;\n"
                  "  int es = ucl::GetGroupId<0>();\n"
                  "  int linear_tb = ucl::GetGroupId<1>();\n"
                  "  int tb = linear_tb / args.logits.Batch();\n"
                  "  int B = linear_tb % args.logits.Batch();\n"
                  "  args.logits.SetBatchRef(B);\n"
                  "  __local float red[",
                  router_tokens * (wave_router ? 4 : 128),
                  "];\n"
                  "  int row_base = (es * 4 + sub) * args.d_slices;\n");
  for (int j = 0; j < router_tokens; ++j) {
    absl::StrAppend(&gemv_code, "  int t", j, " = min(tb * ", router_tokens,
                    " + ", j, ", args.seq_len - 1);\n", "  float p", j,
                    " = 0.0f;\n");
  }
  if (wave_router && d_slices % 2 == 0) {
    absl::StrAppend(
        &gemv_code,
        "  for (int s = lane * 2; s < args.d_slices; s += 64) {\n"
        "    float4 wv0 = "
        "ucl::Convert<float4>(args.router_w.Read(row_base + s));\n"
        "    float4 wv1 = "
        "ucl::Convert<float4>(args.router_w.Read(row_base + s + 1));\n");
    for (int j = 0; j < router_tokens; ++j) {
      absl::StrAppend(&gemv_code, "    p", j,
                      " += dot(ucl::Convert<float4>(args.x.Read(t", j,
                      ", B, s)), wv0) + "
                      "dot(ucl::Convert<float4>(args.x.Read(t",
                      j, ", B, s + 1)), wv1);\n");
    }
    absl::StrAppend(&gemv_code, "  }\n");
  } else {
    absl::StrAppend(
        &gemv_code,
        "  for (int s = lane; s < args.d_slices; s += 32) {\n"
        "    float4 wv = "
        "ucl::Convert<float4>(args.router_w.Read(row_base + s));\n");
    for (int j = 0; j < router_tokens; ++j) {
      absl::StrAppend(&gemv_code, "    p", j,
                      " += dot(ucl::Convert<float4>(args.x.Read(t", j,
                      ", B, s)), wv);\n");
    }
    absl::StrAppend(&gemv_code, "  }\n");
  }
  if (wave_router) {
    for (int j = 0; j < router_tokens; ++j) {
      for (int stride : {16, 8, 4, 2, 1}) {
        absl::StrAppend(&gemv_code, "  p", j, " += ucl::WaveShuffleXor(p", j,
                        ", ", stride, "u);\n");
      }
    }
    absl::StrAppend(&gemv_code, "  if (lane == 0) {\n");
    for (int j = 0; j < router_tokens; ++j) {
      absl::StrAppend(&gemv_code, "    red[", j * 4, " + sub] = p", j, ";\n");
    }
    absl::StrAppend(
        &gemv_code,
        "  }\n"
        "  ucl::SyncThreads<WorkGroup, Local>();\n"
        "  if (tid < ",
        router_tokens,
        ") {\n"
        "    int t = tb * ",
        router_tokens,
        " + tid;\n"
        "    if (t < args.seq_len) {\n"
        "      int o = tid * 4;\n"
        "      float4 r = ucl::Init<float4>(red[o], red[o + 1], red[o + 2], "
        "red[o + 3]);\n"
        "      { args.logits::type lrt_wv = "
        "ucl::Convert<args.logits::type>(r); "
        "args.logits.Write(lrt_wv, t, 0, es); }\n"
        "    }\n"
        "  }\n"
        "}\n");
    ResolveWaveSimd(gpu_info, &gemv_code);
  } else {
    for (int j = 0; j < router_tokens; ++j) {
      absl::StrAppend(&gemv_code, "  red[", j * 128, " + tid] = p", j, ";\n");
    }
    absl::StrAppend(&gemv_code,
                    "  ucl::SyncThreads<WorkGroup, Local>();\n"
                    "  for (int stride = 16; stride > 0; stride >>= 1) {\n"
                    "    if (lane < stride) {\n");
    for (int j = 0; j < router_tokens; ++j) {
      absl::StrAppend(&gemv_code, "      red[", j * 128, " + tid] += red[",
                      j * 128, " + tid + stride];\n");
    }
    absl::StrAppend(
        &gemv_code,
        "    }\n"
        "    ucl::SyncThreads<WorkGroup, Local>();\n"
        "  }\n"
        "  if (tid < ",
        router_tokens,
        ") {\n"
        "    int t = tb * ",
        router_tokens,
        " + tid;\n"
        "    if (t < args.seq_len) {\n"
        "      int o = tid * 128;\n"
        "      float4 r = ucl::Init<float4>(red[o], red[o + 32], red[o + 64], "
        "red[o + 96]);\n"
        "      { args.logits::type lrt_wv = "
        "ucl::Convert<args.logits::type>(r); "
        "args.logits.Write(lrt_wv, t, 0, es); }\n"
        "    }\n"
        "  }\n"
        "}\n");
  }
  gemv_op->code_ = std::move(gemv_code);
  ctx.gpu_model_builder->AddGpuOperation({router_input, router_w.weight_handle},
                                         {*router_logits}, std::move(gemv_op),
                                         "moe_router_gemv");
}

// Emits register-only Metal Wave32 router top-k selection from `args.logits`
// (for a 32-lane SIMD group indexed by `lane_var`, with `num_experts <= 256`
// and `top_k <= 32`). Leaves `my_idx` and `my_w` in each lane (`0..top_k-1`)
// with zero threadgroup memory and zero barriers.
std::string EmitMetalWave32TopKRegisters(const SparseMoeGatedMlpOperation& data,
                                         int num_experts,
                                         absl::string_view lane_var,
                                         bool scalar_router_logits = false) {
  const int per_lane = (num_experts + 31) / 32;
  std::string rc;
  for (int i = 0; i < per_lane; ++i) {
    if (scalar_router_logits) {
      absl::StrAppend(&rc, "  float l_", i, " = -3.0e38f;\n", "  {\n",
                      "    int e = ", lane_var, " + ", i * 32, ";\n",
                      "    if (e < args.num_experts) {\n", "      l_", i,
                      " = ucl::Convert<float4>(args.logits.Read(t, e, 0)).x;\n",
                      "    }\n", "  }\n");
    } else {
      absl::StrAppend(&rc, "  float l_", i, " = -3.0e38f;\n", "  {\n",
                      "    int e = ", lane_var, " + ", i * 32, ";\n",
                      "    if (e < args.num_experts) {\n",
                      "      float4 lv = "
                      "ucl::Convert<float4>(args.logits.Read(t, 0, e >> 2));\n",
                      "      int c = e & 3;\n", "      l_", i,
                      " = (c == 0) ? lv.x : ((c == 1) ? lv.y : ((c == 2) ? "
                      "lv.z : lv.w));\n",
                      "    }\n", "  }\n");
    }
  }
  if (data.use_sigmoid_gating) {
    for (int i = 0; i < per_lane; ++i) {
      absl::StrAppend(&rc, "  float lp_", i, " = (", lane_var, " + ", i * 32,
                      " < args.num_experts) ? (1.0f / (1.0f + exp(-l_", i,
                      "))) : 0.0f;\n");
    }
  } else {
    absl::StrAppend(&rc, "  float lane_max = l_0;\n");
    for (int i = 1; i < per_lane; ++i) {
      absl::StrAppend(&rc, "  lane_max = max(lane_max, l_", i, ");\n");
    }
    absl::StrAppend(&rc, "  float max_l = simd_max(lane_max);\n",
                    "  float lane_sum = 0.0f;\n");
    for (int i = 0; i < per_lane; ++i) {
      absl::StrAppend(&rc, "  float lp_", i, " = (", lane_var, " + ", i * 32,
                      " < args.num_experts) ? exp(l_", i, " - max_l) : 0.0f;\n",
                      "  lane_sum += lp_", i, ";\n");
    }
    absl::StrAppend(
        &rc,
        "  float sum_exp = simd_sum(lane_sum);\n"
        "  float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;\n");
    for (int i = 0; i < per_lane; ++i) {
      absl::StrAppend(&rc, "  lp_", i, " *= inv_sum;\n");
    }
  }
  for (int i = 0; i < per_lane; ++i) {
    if (data.has_expert_bias) {
      absl::StrAppend(
          &rc, "  float ls_", i, " = -3.0e38f;\n", "  {\n",
          "    int e = ", lane_var, " + ", i * 32, ";\n",
          "    if (e < args.num_experts) {\n",
          "      float4 bv = "
          "ucl::Convert<float4>(args.expert_bias.Read(e >> 2));\n",
          "      int c = e & 3;\n",
          "      float b_val = (c == 0) ? bv.x : ((c == 1) ? bv.y : ((c == "
          "2) ? bv.z : bv.w));\n",
          "      ls_", i, " = lp_", i, " + b_val;\n", "    }\n", "  }\n");
    } else {
      absl::StrAppend(&rc, "  float ls_", i, " = (", lane_var, " + ", i * 32,
                      " < args.num_experts) ? lp_", i, " : -3.0e38f;\n");
    }
  }
  absl::StrAppend(&rc,
                  "  int my_idx = 0;\n"
                  "  float my_w = 0.0f;\n"
                  "  float sum_w = 0.0f;\n"
                  "  for (int k = 0; k < args.top_k; ++k) {\n"
                  "    float lane_s = -3.0e38f;\n"
                  "    int lane_e = args.num_experts;\n"
                  "    float lane_p = 0.0f;\n");
  for (int i = 0; i < per_lane; ++i) {
    absl::StrAppend(&rc, "    if (ls_", i, " > lane_s) { lane_s = ls_", i,
                    "; lane_e = ", lane_var, " + ", i * 32, "; lane_p = lp_", i,
                    "; }\n");
  }
  absl::StrAppend(&rc,
                  "    float best_s = lane_s;\n"
                  "    int best_e = lane_e;\n"
                  "    float best_p = lane_p;\n");
  for (int mask : {16, 8, 4, 2, 1}) {
    absl::StrAppend(
        &rc, "    {\n", "      float s_o = simd_shuffle_xor(best_s, ", mask,
        "u);\n", "      int e_o = simd_shuffle_xor(best_e, ", mask, "u);\n",
        "      float p_o = simd_shuffle_xor(best_p, ", mask, "u);\n",
        "      if (s_o > best_s || (s_o == best_s && e_o < "
        "best_e)) {\n",
        "        best_s = s_o; best_e = e_o; best_p = p_o;\n", "      }\n",
        "    }\n");
  }
  absl::StrAppend(&rc,
                  "    best_e = min(best_e, args.num_experts - 1);\n"
                  "    sum_w += best_p;\n"
                  "    if (",
                  lane_var,
                  " == k) {\n"
                  "      my_idx = best_e;\n"
                  "      my_w = best_p;\n"
                  "    }\n");
  for (int i = 0; i < per_lane; ++i) {
    absl::StrAppend(&rc, "    if (", lane_var, " + ", i * 32,
                    " == best_e) { ls_", i, " = -3.0e38f; }\n");
  }
  absl::StrAppend(&rc, "  }\n");
  if (data.norm_topk_prob) {
    absl::StrAppend(
        &rc,
        "  float inv_norm = args.routed_scale / (sum_w + args.norm_eps);\n");
  } else {
    absl::StrAppend(&rc, "  float inv_norm = args.routed_scale;\n");
  }
  absl::StrAppend(&rc, "  if (", lane_var, " < args.top_k) {\n",
                  "    my_w *= inv_norm;\n");
  if (data.has_per_expert_scale) {
    absl::StrAppend(
        &rc,
        "    float4 sv = "
        "ucl::Convert<float4>(args.per_expert_scale.Read(my_idx >> 2));\n"
        "    int sc = my_idx & 3;\n"
        "    float s_val = (sc == 0) ? sv.x : ((sc == 1) ? sv.y : ((sc == 2) "
        "? sv.z : sv.w));\n"
        "    my_w *= s_val;\n");
  }
  absl::StrAppend(&rc,
                  "  } else {\n"
                  "    my_idx = 0;\n"
                  "    my_w = 0.0f;\n"
                  "  }\n");
  return rc;
}

// Generates the register-resident OpenCL `moe_router_topk` kernel: each of the
// 32 lanes reads 1-2 `float4` logit slices (4x fewer loads than
// scalar-per-expert reads), holds its `<= 8` expert probs/scores in scalar
// registers (cutting `__local` memory from 3.5 KiB to 640 B), and runs 2-step
// parallel `32 -> 8 -> 1` reductions instead of 32-iteration serial loops.
std::string GenerateOpenClRegMoeRouterTopKCode(
    const SparseMoeGatedMlpOperation& data, int num_experts,
    bool scalar_router_logits = false) {
  const int e_slices = (num_experts + 3) / 4;
  const int slices_per_lane = (e_slices + 31) / 32;  // 1 or 2.
  const int per_lane = slices_per_lane * 4;
  std::string rc =
      "__attribute__((reqd_work_group_size(32, 1, 1)))\n"
      "MAIN_FUNCTION($0) {\n"
      "  int tid = ucl::GetLocalId<0>();\n"
      "  int linear_tb = ucl::GetGroupId<1>();\n"
      "  int t = linear_tb / args.sel_idx.Batch();\n"
      "  int B = linear_tb % args.sel_idx.Batch();\n"
      "  args.sel_idx.SetBatchRef(B);\n"
      "  args.sel_w.SetBatchRef(B);\n"
      "  args.logits.SetBatchRef(B);\n"
      "  __local float red_s[32];\n"
      "  __local int red_e[32];\n"
      "  __local float red_p[32];\n"
      "  __local int chosen_idx[32];\n"
      "  __local float chosen_w[32];\n";
  for (int i = 0; i < per_lane; ++i) {
    absl::StrAppend(&rc, "  float p", i, " = 0.0f;\n  float s", i,
                    " = -3.0e38f;\n  int e", i, " = args.num_experts;\n");
  }
  for (int j = 0; j < slices_per_lane; ++j) {
    const int base = j * 4;
    absl::StrAppend(&rc, "  {\n    int sl = tid + ", j * 32, ";\n    if (sl < ",
                    e_slices, ") {\n",
                    scalar_router_logits
                        ? ""
                        : "      float4 lv = ucl::Convert<float4>("
                          "args.logits.Read(t, 0, sl));\n");
    if (data.has_expert_bias) {
      absl::StrAppend(&rc,
                      "      float4 bv = "
                      "ucl::Convert<float4>(args.expert_bias.Read(sl));\n");
    }
    static constexpr char kComp[] = {'x', 'y', 'z', 'w'};
    for (int c = 0; c < 4; ++c) {
      const int idx = base + c;
      absl::StrAppend(
          &rc, "      int ec", c, " = sl * 4 + ", c, ";\n      if (ec", c,
          " < args.num_experts) {\n", "        e", idx, " = ec", c,
          ";\n        p", idx, " = ",
          scalar_router_logits
              ? absl::StrCat("ucl::Convert<float4>(args.logits.Read(t, ec", c,
                             ", 0)).x")
              : absl::StrCat("lv.", std::string(1, kComp[c])),
          ";\n");
      if (data.has_expert_bias) {
        absl::StrAppend(&rc, "        s", idx, " = bv.",
                        std::string(1, kComp[c]), ";\n");
      }
      absl::StrAppend(&rc, "      }\n");
    }
    absl::StrAppend(&rc, "    }\n  }\n");
  }
  if (data.use_sigmoid_gating) {
    for (int i = 0; i < per_lane; ++i) {
      absl::StrAppend(&rc, "  if (e", i, " < args.num_experts) {\n    p", i,
                      " = 1.0f / (1.0f + exp(-p", i, "));\n    s", i, " = ",
                      data.has_expert_bias ? absl::StrCat("p", i, " + s", i)
                                           : absl::StrCat("p", i),
                      ";\n  }\n");
    }
  } else {
    absl::StrAppend(&rc, "  float lane_max = -3.0e38f;\n");
    for (int i = 0; i < per_lane; ++i) {
      absl::StrAppend(&rc, "  if (e", i,
                      " < args.num_experts) lane_max = max(lane_max, p", i,
                      ");\n");
    }
    absl::StrAppend(
        &rc,
        "  red_s[tid] = lane_max;\n"
        "  ucl::SyncThreads<WorkGroup, Local>();\n"
        "  if (tid < 8) {\n"
        "    red_s[tid] = max(max(red_s[tid], red_s[tid + 8]), "
        "max(red_s[tid + 16], red_s[tid + 24]));\n"
        "  }\n"
        "  ucl::SyncThreads<WorkGroup, Local>();\n"
        "  float max_l = max(max(max(red_s[0], red_s[1]), max(red_s[2], "
        "red_s[3])), max(max(red_s[4], red_s[5]), max(red_s[6], "
        "red_s[7])));\n"
        "  ucl::SyncThreads<WorkGroup, Local>();\n"
        "  float lane_sum = 0.0f;\n");
    for (int i = 0; i < per_lane; ++i) {
      absl::StrAppend(&rc, "  if (e", i, " < args.num_experts) {\n    p", i,
                      " = exp(p", i, " - max_l);\n    lane_sum += p", i,
                      ";\n  }\n");
    }
    absl::StrAppend(
        &rc,
        "  red_s[tid] = lane_sum;\n"
        "  ucl::SyncThreads<WorkGroup, Local>();\n"
        "  if (tid < 8) {\n"
        "    red_s[tid] += red_s[tid + 8] + red_s[tid + 16] + "
        "red_s[tid + 24];\n"
        "  }\n"
        "  ucl::SyncThreads<WorkGroup, Local>();\n"
        "  float sum_exp = red_s[0] + red_s[1] + red_s[2] + red_s[3] + "
        "red_s[4] + red_s[5] + red_s[6] + red_s[7];\n"
        "  ucl::SyncThreads<WorkGroup, Local>();\n"
        "  float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;\n");
    for (int i = 0; i < per_lane; ++i) {
      absl::StrAppend(&rc, "  if (e", i, " < args.num_experts) {\n    p", i,
                      " *= inv_sum;\n    s", i, " = ",
                      data.has_expert_bias ? absl::StrCat("p", i, " + s", i)
                                           : absl::StrCat("p", i),
                      ";\n  }\n");
    }
  }
  absl::StrAppend(&rc,
                  "  float sum_w = 0.0f;\n"
                  "  for (int k = 0; k < args.top_k; ++k) {\n"
                  "    float lane_s = -3.0e38f;\n"
                  "    int lane_e = args.num_experts;\n"
                  "    float lane_p = 0.0f;\n");
  for (int i = 0; i < per_lane; ++i) {
    absl::StrAppend(&rc, "    if (s", i, " > lane_s) {\n      lane_s = s", i,
                    ";\n      lane_e = e", i, ";\n      lane_p = p", i,
                    ";\n    }\n");
  }
  absl::StrAppend(&rc,
                  "    red_s[tid] = lane_s;\n"
                  "    red_e[tid] = lane_e;\n"
                  "    red_p[tid] = lane_p;\n"
                  "    ucl::SyncThreads<WorkGroup, Local>();\n"
                  "    if (tid < 8) {\n"
                  "      float bs = red_s[tid];\n"
                  "      int be = red_e[tid];\n"
                  "      float bp = red_p[tid];\n"
                  "      for (int o = 8; o < 32; o += 8) {\n"
                  "        float cs = red_s[tid + o];\n"
                  "        int ce = red_e[tid + o];\n"
                  "        if (cs > bs || (cs == bs && ce < be)) {\n"
                  "          bs = cs; be = ce; bp = red_p[tid + o];\n"
                  "        }\n"
                  "      }\n"
                  "      red_s[tid] = bs;\n"
                  "      red_e[tid] = be;\n"
                  "      red_p[tid] = bp;\n"
                  "    }\n"
                  "    ucl::SyncThreads<WorkGroup, Local>();\n"
                  "    float best_s = red_s[0];\n"
                  "    int best_e = red_e[0];\n"
                  "    float best_p = red_p[0];\n"
                  "    for (int i = 1; i < 8; ++i) {\n"
                  "      float cs = red_s[i];\n"
                  "      int ce = red_e[i];\n"
                  "      if (cs > best_s || (cs == best_s && ce < best_e)) {\n"
                  "        best_s = cs; best_e = ce; best_p = red_p[i];\n"
                  "      }\n"
                  "    }\n"
                  "    best_e = min(best_e, args.num_experts - 1);\n"
                  "    if (tid == 0) {\n"
                  "      chosen_idx[k] = best_e;\n"
                  "      chosen_w[k] = best_p;\n"
                  "      sum_w += best_p;\n"
                  "    }\n"
                  "    ucl::SyncThreads<WorkGroup, Local>();\n");
  for (int i = 0; i < per_lane; ++i) {
    absl::StrAppend(&rc, "    if (e", i, " == best_e) s", i, " = -3.0e38f;\n");
  }
  absl::StrAppend(&rc, "  }\n  if (tid == 0) {\n");
  if (data.norm_topk_prob) {
    absl::StrAppend(&rc,
                    "    float inv_norm = args.routed_scale / (sum_w + "
                    "args.norm_eps);\n");
  } else {
    absl::StrAppend(&rc, "    float inv_norm = args.routed_scale;\n");
  }
  if (data.has_per_expert_scale) {
    absl::StrAppend(
        &rc,
        "    for (int k = 0; k < args.top_k; ++k) {\n"
        "      int e_idx = chosen_idx[k];\n"
        "      float4 sv = "
        "ucl::Convert<float4>(args.per_expert_scale.Read(e_idx / 4));\n"
        "      int sc = e_idx % 4;\n"
        "      float s_val = sv.w;\n"
        "      if (sc == 0) {\n"
        "        s_val = sv.x;\n"
        "      } else if (sc == 1) {\n"
        "        s_val = sv.y;\n"
        "      } else if (sc == 2) {\n"
        "        s_val = sv.z;\n"
        "      }\n"
        "      chosen_w[k] *= s_val;\n"
        "    }\n");
  }
  absl::StrAppend(
      &rc,
      "    for (int ks = 0; ks < args.k_slices; ++ks) {\n"
      "      int k0 = ks * 4;\n"
      "      int i0 = 0; int i1 = 0; int i2 = 0; int i3 = 0;\n"
      "      float w0 = 0.0f; float w1 = 0.0f; float w2 = 0.0f; float w3 = "
      "0.0f;\n"
      "      if (k0 + 0 < args.top_k) { i0 = chosen_idx[k0 + 0]; w0 = "
      "chosen_w[k0 + 0] * inv_norm; }\n"
      "      if (k0 + 1 < args.top_k) { i1 = chosen_idx[k0 + 1]; w1 = "
      "chosen_w[k0 + 1] * inv_norm; }\n"
      "      if (k0 + 2 < args.top_k) { i2 = chosen_idx[k0 + 2]; w2 = "
      "chosen_w[k0 + 2] * inv_norm; }\n"
      "      if (k0 + 3 < args.top_k) { i3 = chosen_idx[k0 + 3]; w3 = "
      "chosen_w[k0 + 3] * inv_norm; }\n"
      "      int4 iv = ucl::Init<int4>(i0, i1, i2, i3);\n"
      "      float4 wv = ucl::Init<float4>(w0, w1, w2, w3);\n"
      "      { args.sel_idx::type lrt_wv = "
      "ucl::Convert<args.sel_idx::type>(iv); args.sel_idx.Write(lrt_wv, t, "
      "0, ks); }\n"
      "      { args.sel_w::type lrt_wv = ucl::Convert<args.sel_w::type>(wv); "
      "args.sel_w.Write(lrt_wv, t, 0, ks); }\n"
      "    }\n"
      "  }\n"
      "}\n");
  return rc;
}

// --------------------------------------------------------------------------
// Kernel 1: Router GEMV (unless precomputed by Kernel 1a) + Sigmoid/Softmax
// + Bias Top-K + Norm + Scale
// --------------------------------------------------------------------------
void AddMoeRouterTopKOp(SparseMoeLowering& m) {
  MlDriftBuildContext& ctx = m.ctx;
  const SparseMoeGatedMlpOperation& data = m.data;
  const ml_drift::GpuInfo& gpu_info = m.gpu_info;
  const int batch = m.batch;
  const int seq_len = m.seq_len;
  const int num_experts = m.num_experts;
  const int top_k = m.top_k;
  const int d_slices = m.d_slices;
  const int k_slices = m.k_slices;
  const MlDriftTensorHandle& router_input = m.router_input;
  const MlDriftTensorHandle& sel_idx = m.sel_idx;
  const MlDriftTensorHandle& sel_w = m.sel_w;
  const MoeConstantWeightHandles& router_w = m.router_w;
  const std::optional<MlDriftTensorHandle>& expert_bias_handle =
      m.expert_bias_handle;
  const std::optional<MlDriftTensorHandle>& per_expert_scale_handle =
      m.per_expert_scale_handle;
  const bool parallel_router = m.parallel_router;
  std::optional<MlDriftTensorHandle>& router_logits = m.router_logits;
  auto router_op = std::make_unique<FixedWorkgroupOp>(
      ml_drift::int3(32, seq_len * batch, 1), ml_drift::int3(32, 1, 1));
  std::vector<MlDriftTensorHandle> router_srcs;
  if (parallel_router) {
    router_op->AddSrcTensor("logits", router_logits->tensor_desc);
    router_srcs.push_back(*router_logits);
  } else {
    router_op->AddSrcTensor("x", router_input.tensor_desc);
    router_op->AddSrcTensor("router_w", router_w.weight_handle.tensor_desc);
    router_srcs.push_back(router_input);
    router_srcs.push_back(router_w.weight_handle);
  }
  if (expert_bias_handle.has_value()) {
    router_op->AddSrcTensor("expert_bias", expert_bias_handle->tensor_desc);
    router_srcs.push_back(*expert_bias_handle);
  }
  if (per_expert_scale_handle.has_value()) {
    router_op->AddSrcTensor("per_expert_scale",
                            per_expert_scale_handle->tensor_desc);
    router_srcs.push_back(*per_expert_scale_handle);
  }
  router_op->AddDstTensor("sel_idx", sel_idx.tensor_desc);
  router_op->AddDstTensor("sel_w", sel_w.tensor_desc);
  router_op->args_.AddInt("d_slices", d_slices);
  router_op->args_.AddInt("num_experts", num_experts);
  router_op->args_.AddInt("top_k", top_k);
  router_op->args_.AddInt("k_slices", k_slices);
  router_op->args_.AddFloat("norm_eps", data.norm_eps);
  router_op->args_.AddFloat("routed_scale", data.routed_scaling_factor);

  const bool wave_topk = SupportsExactWave32Shuffle(gpu_info);
  if (parallel_router && wave_topk && gpu_info.IsApiMetal() &&
      num_experts <= 256 && top_k <= 32) {
    // Register-only Metal Wave32 top-k: each lane keeps its `per_lane <= 8`
    // probabilities and scores in scalar registers with zero threadgroup
    // memory and zero workgroup barriers, using hardware `simd_max` /
    // `simd_sum` / `simd_shuffle_xor`.
    std::string rc = absl::StrCat(
        "MAIN_FUNCTION($0) {\n"
        "  int tid = ucl::GetLocalId<0>();\n"
        "  int linear_tb = ucl::GetGroupId<1>();\n"
        "  int t = linear_tb / args.sel_idx.Batch();\n"
        "  int B = linear_tb % args.sel_idx.Batch();\n"
        "  args.sel_idx.SetBatchRef(B);\n"
        "  args.sel_w.SetBatchRef(B);\n"
        "  args.logits.SetBatchRef(B);\n",
        EmitMetalWave32TopKRegisters(data, num_experts, "tid",
                                     m.scalar_router_logits),
        "  for (int ks = 0; ks < args.k_slices; ++ks) {\n"
        "    int k0 = ks * 4;\n"
        "    int i0 = simd_shuffle(my_idx, ushort(k0 + 0));\n"
        "    int i1 = simd_shuffle(my_idx, ushort(k0 + 1));\n"
        "    int i2 = simd_shuffle(my_idx, ushort(k0 + 2));\n"
        "    int i3 = simd_shuffle(my_idx, ushort(k0 + 3));\n"
        "    float w0 = simd_shuffle(my_w, ushort(k0 + 0));\n"
        "    float w1 = simd_shuffle(my_w, ushort(k0 + 1));\n"
        "    float w2 = simd_shuffle(my_w, ushort(k0 + 2));\n"
        "    float w3 = simd_shuffle(my_w, ushort(k0 + 3));\n"
        "    if (tid == 0) {\n"
        "      int4 iv = ucl::Init<int4>(i0, i1, i2, i3);\n"
        "      float4 wv = ucl::Init<float4>(w0, w1, w2, w3);\n"
        "      { args.sel_idx::type lrt_wv = "
        "ucl::Convert<args.sel_idx::type>(iv); "
        "args.sel_idx.Write(lrt_wv, t, 0, ks); }\n"
        "      { args.sel_w::type lrt_wv = "
        "ucl::Convert<args.sel_w::type>(wv); "
        "args.sel_w.Write(lrt_wv, t, 0, ks); }\n"
        "    }\n"
        "  }\n"
        "}\n");
    router_op->code_ = std::move(rc);
    ctx.gpu_model_builder->AddGpuOperation(
        router_srcs, {sel_idx, sel_w}, std::move(router_op), "moe_router_topk");
    return;
  }
  if (parallel_router && !wave_topk && gpu_info.IsApiOpenCl() &&
      num_experts <= 256 && top_k <= 32 &&
      BoolFromEnv("LRT_MOE_TOPK_REG").value_or(true)) {
    router_op->code_ = GenerateOpenClRegMoeRouterTopKCode(
        data, num_experts, m.scalar_router_logits);
    ctx.gpu_model_builder->AddGpuOperation(
        router_srcs, {sel_idx, sel_w}, std::move(router_op), "moe_router_topk");
    return;
  }
  std::string router_code;
  if (wave_topk) {
    router_code = "#pragma OPENCL EXTENSION ucl_wave_simd: enable\n";
  }
  if (gpu_info.IsApiOpenCl()) {
    absl::StrAppend(&router_code,
                    "__attribute__((reqd_work_group_size(32, 1, 1)))\n");
  }
  absl::StrAppend(&router_code,
                  "MAIN_FUNCTION($0) {\n"
                  "  int tid = ucl::GetLocalId<0>();\n"
                  "  int linear_tb = ucl::GetGroupId<1>();\n"
                  "  int t = linear_tb / args.sel_idx.Batch();\n"
                  "  int B = linear_tb % args.sel_idx.Batch();\n"
                  "  args.sel_idx.SetBatchRef(B);\n"
                  "  args.sel_w.SetBatchRef(B);\n",
                  parallel_router ? "  args.logits.SetBatchRef(B);\n" : "",
                  "  __local float logits[", num_experts,
                  "];\n"
                  "  __local float probs[",
                  num_experts,
                  "];\n"
                  "  __local float scores[",
                  num_experts, "];\n");
  if (parallel_router) {
    if (m.scalar_router_logits) {
      absl::StrAppend(&router_code,
                      "  for (int e = tid; e < args.num_experts; e += 32) {\n"
                      "    logits[e] = "
                      "ucl::Convert<float4>(args.logits.Read(t, e, 0)).x;\n"
                      "  }\n"
                      "  ucl::SyncThreads<WorkGroup, Local>();\n");
    } else {
      absl::StrAppend(&router_code,
                      "  for (int e = tid; e < args.num_experts; e += 32) {\n"
                      "    float4 lv = "
                      "ucl::Convert<float4>(args.logits.Read(t, 0, e / 4));\n"
                      "    int c = e % 4;\n"
                      "    float v = lv.w;\n"
                      "    if (c == 0) {\n"
                      "      v = lv.x;\n"
                      "    } else if (c == 1) {\n"
                      "      v = lv.y;\n"
                      "    } else if (c == 2) {\n"
                      "      v = lv.z;\n"
                      "    }\n"
                      "    logits[e] = v;\n"
                      "  }\n"
                      "  ucl::SyncThreads<WorkGroup, Local>();\n");
    }
  } else {
    absl::StrAppend(
        &router_code,
        // Router GEMV in chunks of 32 experts: lanes stride over the hidden
        // slices (coalesced `x` / weight reads) accumulating 32 partial dot
        // products in registers, then lane `j` reduces expert `e0 + j` from
        // local memory. Two barriers per chunk instead of 6 per expert, which
        // dominated decode latency for 256 experts.
        "  __local float red[1056];\n"
        "  for (int e0 = 0; e0 < args.num_experts; e0 += 32) {\n"
        "    float part[32];\n"
        "    for (int j = 0; j < 32; ++j) {\n      part[j] = 0.0f;\n    }\n"
        "    for (int s = tid; s < args.d_slices; s += 32) {\n"
        "      float4 xv = ucl::Convert<float4>(args.x.Read(t, B, s));\n"
        "      for (int j = 0; j < 32; ++j) {\n"
        "        int e = min(e0 + j, args.num_experts - 1);\n"
        "        float4 wv = "
        "ucl::Convert<float4>(args.router_w.Read(e * args.d_slices + s));\n"
        "        part[j] += dot(xv, wv);\n"
        "      }\n"
        "    }\n"
        "    for (int j = 0; j < 32; ++j) {\n      red[j * 33 + tid] = "
        "part[j];\n    }\n"
        "    ucl::SyncThreads<WorkGroup, Local>();\n"
        "    if (e0 + tid < args.num_experts) {\n"
        "      float sum = 0.0f;\n"
        "      for (int i = 0; i < 32; ++i) {\n        sum += red[tid * 33 + "
        "i];\n      }\n"
        "      logits[e0 + tid] = sum;\n"
        "    }\n"
        "    ucl::SyncThreads<WorkGroup, Local>();\n"
        "  }\n");
  }
  // Scoring and top-k are distributed over the 32 lanes (lane `tid` owns
  // experts `tid, tid + 32, ...`): softmax max / sum and every top-k argmax
  // round are reduced with 32-wide subgroup shuffles (or through local
  // memory), instead of one lane scanning all experts `top_k + 3` times
  // (which dominated decode latency for 256 experts). Ties resolve to the
  // lowest expert index, as in a serial scan.
  if (!wave_topk) {
    absl::StrAppend(&router_code,
                    "  __local float red_s[32];\n"
                    "  __local int red_e[32];\n");
  }
  if (data.use_sigmoid_gating) {
    absl::StrAppend(&router_code,
                    "  for (int e = tid; e < args.num_experts; e += 32) {\n"
                    "    probs[e] = 1.0f / (1.0f + exp(-logits[e]));\n"
                    "  }\n");
  } else {
    absl::StrAppend(
        &router_code,
        "  float lane_max = -3.0e38f;\n"
        "  for (int e = tid; e < args.num_experts; e += 32) {\n"
        "    lane_max = max(lane_max, logits[e]);\n"
        "  }\n",
        wave_topk ? "  float max_l = lane_max;\n"
                    "    max_l = max(max_l, ucl::WaveShuffleXor(max_l, 16u));\n"
                    "    max_l = max(max_l, ucl::WaveShuffleXor(max_l, 8u));\n"
                    "    max_l = max(max_l, ucl::WaveShuffleXor(max_l, 4u));\n"
                    "    max_l = max(max_l, ucl::WaveShuffleXor(max_l, 2u));\n"
                    "    max_l = max(max_l, ucl::WaveShuffleXor(max_l, 1u));\n"
                  : "  red_s[tid] = lane_max;\n"
                    "  ucl::SyncThreads<WorkGroup, Local>();\n"
                    "  float max_l = red_s[0];\n"
                    "  for (int i = 1; i < 32; ++i) {\n"
                    "    max_l = max(max_l, red_s[i]);\n"
                    "  }\n"
                    "  ucl::SyncThreads<WorkGroup, Local>();\n",
        "  float lane_sum = 0.0f;\n"
        "  for (int e = tid; e < args.num_experts; e += 32) {\n"
        "    float p = exp(logits[e] - max_l);\n"
        "    probs[e] = p;\n"
        "    lane_sum += p;\n"
        "  }\n",
        wave_topk ? "  float sum_exp = lane_sum;\n"
                    "    sum_exp += ucl::WaveShuffleXor(sum_exp, 16u);\n"
                    "    sum_exp += ucl::WaveShuffleXor(sum_exp, 8u);\n"
                    "    sum_exp += ucl::WaveShuffleXor(sum_exp, 4u);\n"
                    "    sum_exp += ucl::WaveShuffleXor(sum_exp, 2u);\n"
                    "    sum_exp += ucl::WaveShuffleXor(sum_exp, 1u);\n"
                  : "  red_s[tid] = lane_sum;\n"
                    "  ucl::SyncThreads<WorkGroup, Local>();\n"
                    "  float sum_exp = 0.0f;\n"
                    "  for (int i = 0; i < 32; ++i) {\n"
                    "    sum_exp += red_s[i];\n"
                    "  }\n",
        "  float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;\n"
        "  for (int e = tid; e < args.num_experts; e += 32) {\n"
        "    probs[e] *= inv_sum;\n"
        "  }\n");
  }
  if (data.has_expert_bias) {
    absl::StrAppend(&router_code,
                    "  for (int e = tid; e < args.num_experts; e += 32) {\n"
                    "    float4 bv = "
                    "ucl::Convert<float4>(args.expert_bias.Read(e / 4));\n"
                    "    int c = e % 4;\n"
                    "    float b_val = bv.w;\n"
                    "    if (c == 0) {\n"
                    "      b_val = bv.x;\n"
                    "    } else if (c == 1) {\n"
                    "      b_val = bv.y;\n"
                    "    } else if (c == 2) {\n"
                    "      b_val = bv.z;\n"
                    "    }\n"
                    "    scores[e] = probs[e] + b_val;\n"
                    "  }\n");
  } else {
    absl::StrAppend(&router_code,
                    "  for (int e = tid; e < args.num_experts; e += 32) {\n"
                    "    scores[e] = probs[e];\n"
                    "  }\n");
  }
  absl::StrAppend(
      &router_code,
      "  ucl::SyncThreads<WorkGroup, Local>();\n"
      // Only lane 0 writes the selection, so it lives in local memory
      // instead of dynamically indexed private arrays in every lane.
      "  __local int chosen_idx[32];\n"
      "  __local float chosen_w[32];\n"
      "  float sum_w = 0.0f;\n"
      "  for (int k = 0; k < args.top_k; ++k) {\n"
      "    float lane_s = -3.0e38f;\n"
      "    int lane_e = args.num_experts;\n"
      "    for (int e = tid; e < args.num_experts; e += 32) {\n"
      "      float s = scores[e];\n"
      "      if (s > lane_s) {\n"
      "        lane_s = s;\n"
      "        lane_e = e;\n"
      "      }\n"
      "    }\n",
      wave_topk
          ? "    float best_s = lane_s;\n"
            "    int best_e = lane_e;\n"
            "      float s16 = ucl::WaveShuffleXor(best_s, 16u);\n"
            "      int e16 = ucl::WaveShuffleXor(best_e, 16u);\n"
            "      if (s16 > best_s || (s16 == best_s && e16 < best_e)) {\n"
            "        best_s = s16;\n"
            "        best_e = e16;\n"
            "      }\n"
            "      float s8 = ucl::WaveShuffleXor(best_s, 8u);\n"
            "      int e8 = ucl::WaveShuffleXor(best_e, 8u);\n"
            "      if (s8 > best_s || (s8 == best_s && e8 < best_e)) {\n"
            "        best_s = s8;\n"
            "        best_e = e8;\n"
            "      }\n"
            "      float s4 = ucl::WaveShuffleXor(best_s, 4u);\n"
            "      int e4 = ucl::WaveShuffleXor(best_e, 4u);\n"
            "      if (s4 > best_s || (s4 == best_s && e4 < best_e)) {\n"
            "        best_s = s4;\n"
            "        best_e = e4;\n"
            "      }\n"
            "      float s2 = ucl::WaveShuffleXor(best_s, 2u);\n"
            "      int e2 = ucl::WaveShuffleXor(best_e, 2u);\n"
            "      if (s2 > best_s || (s2 == best_s && e2 < best_e)) {\n"
            "        best_s = s2;\n"
            "        best_e = e2;\n"
            "      }\n"
            "      float s1 = ucl::WaveShuffleXor(best_s, 1u);\n"
            "      int e1 = ucl::WaveShuffleXor(best_e, 1u);\n"
            "      if (s1 > best_s || (s1 == best_s && e1 < best_e)) {\n"
            "        best_s = s1;\n"
            "        best_e = e1;\n"
            "      }\n"
          : "    red_s[tid] = lane_s;\n"
            "    red_e[tid] = lane_e;\n"
            "    ucl::SyncThreads<WorkGroup, Local>();\n"
            "    float best_s = red_s[0];\n"
            "    int best_e = red_e[0];\n"
            "    for (int i = 1; i < 32; ++i) {\n"
            "      float s = red_s[i];\n"
            "      int e = red_e[i];\n"
            "      if (s > best_s || (s == best_s && e < best_e)) {\n"
            "        best_s = s;\n"
            "        best_e = e;\n"
            "      }\n"
            "    }\n",
      "    best_e = min(best_e, args.num_experts - 1);\n"
      "    if (tid == 0) {\n"
      "      chosen_idx[k] = best_e;\n"
      "      chosen_w[k] = probs[best_e];\n"
      "      sum_w += probs[best_e];\n"
      "    }\n",
      wave_topk ? "" : "    ucl::SyncThreads<WorkGroup, Local>();\n",
      "    if (tid == best_e % 32) {\n"
      // The lane initial value, so a picked expert is never picked again.
      "      scores[best_e] = -3.0e38f;\n"
      "    }\n"
      "  }\n"
      "  if (tid == 0) {\n");
  if (data.norm_topk_prob) {
    absl::StrAppend(&router_code,
                    "    float inv_norm = args.routed_scale / (sum_w + "
                    "args.norm_eps);\n");
  } else {
    absl::StrAppend(&router_code, "    float inv_norm = args.routed_scale;\n");
  }
  if (data.has_per_expert_scale) {
    absl::StrAppend(
        &router_code,
        "    for (int k = 0; k < args.top_k; ++k) {\n"
        "      int e_idx = chosen_idx[k];\n"
        "      float4 sv = "
        "ucl::Convert<float4>(args.per_expert_scale.Read(e_idx / 4));\n"
        "      int sc = e_idx % 4;\n"
        "      float s_val = sv.w;\n"
        "      if (sc == 0) {\n"
        "        s_val = sv.x;\n"
        "      } else if (sc == 1) {\n"
        "        s_val = sv.y;\n"
        "      } else if (sc == 2) {\n"
        "        s_val = sv.z;\n"
        "      }\n"
        "      chosen_w[k] *= s_val;\n"
        "    }\n");
  }
  absl::StrAppend(
      &router_code,
      "    for (int ks = 0; ks < args.k_slices; ++ks) {\n"
      "      int k0 = ks * 4;\n"
      "      int i0 = 0; int i1 = 0; int i2 = 0; int i3 = 0;\n"
      "      float w0 = 0.0f; float w1 = 0.0f; float w2 = 0.0f; float w3 = "
      "0.0f;\n"
      "      if (k0 + 0 < args.top_k) { i0 = chosen_idx[k0 + 0]; w0 = "
      "chosen_w[k0 + 0] * inv_norm; }\n"
      "      if (k0 + 1 < args.top_k) { i1 = chosen_idx[k0 + 1]; w1 = "
      "chosen_w[k0 + 1] * inv_norm; }\n"
      "      if (k0 + 2 < args.top_k) { i2 = chosen_idx[k0 + 2]; w2 = "
      "chosen_w[k0 + 2] * inv_norm; }\n"
      "      if (k0 + 3 < args.top_k) { i3 = chosen_idx[k0 + 3]; w3 = "
      "chosen_w[k0 + 3] * inv_norm; }\n"
      "      int4 iv = ucl::Init<int4>(i0, i1, i2, i3);\n"
      "      float4 wv = ucl::Init<float4>(w0, w1, w2, w3);\n"
      "      { args.sel_idx::type lrt_wv = "
      "ucl::Convert<args.sel_idx::type>(iv); args.sel_idx.Write(lrt_wv, t, "
      "0, ks); }\n"
      "      { args.sel_w::type lrt_wv = ucl::Convert<args.sel_w::type>(wv); "
      "args.sel_w.Write(lrt_wv, t, 0, ks); }\n"
      "    }\n"
      "  }\n"
      "}\n");
  if (wave_topk) ResolveWaveSimd(gpu_info, &router_code);
  router_op->code_ = std::move(router_code);
  ctx.gpu_model_builder->AddGpuOperation(
      router_srcs, {sel_idx, sel_w}, std::move(router_op), "moe_router_topk");
}

bool UseDecodeMoeEnvDefaultTrue(const char* env_name) {
  if (const char* env = std::getenv(env_name);
      env != nullptr && absl::string_view(env) == "0") {
    return false;
  }
  return true;
}

// Appends the 4-row blockwise INT4 scale/zero-point load and dequantized dot
// product loop shared by `AddSmemDecodeMoeUpInt4Op` and `AddDecodeMoeUpOp`.
void AppendInt4Block32Up4Rows(std::string* up_code,
                              const ml_drift::GpuInfo& gpu_info, int gate_s_div,
                              int up_s_div, bool has_gate_zp, bool has_up_zp,
                              bool use_opencl_bitmask) {
  for (int m = 0; m < 4; ++m) {
    const std::string g_acc = absl::StrCat("g", m);
    const std::string u_acc = absl::StrCat("u", m);
    absl::StrAppend(up_code, "    {\n", "      int blk_idx = (r0 + ", m,
                    ") * args.blocks_per_row + b;\n");
    if (gate_s_div == 1 && up_s_div == 1) {
      absl::StrAppend(up_code, "      int sc = blk_idx & 3;\n");
      AppendReadPaddedFloatScalar(up_code, "      ", "gs", "gate_s", "blk_idx",
                                  "sc");
      AppendReadPaddedFloatScalar(up_code, "      ", "us", "up_s", "blk_idx",
                                  "sc");
      if (has_gate_zp) {
        AppendReadPaddedFloatScalar(up_code, "      ", "gzp", "gate_zp",
                                    "blk_idx", "sc");
      }
      if (has_up_zp) {
        AppendReadPaddedFloatScalar(up_code, "      ", "uzp", "up_zp",
                                    "blk_idx", "sc");
      }
    } else {
      absl::StrAppend(up_code, "      int g_sidx = ",
                      ScaleBlockIndexExpr("blk_idx", gate_s_div),
                      ";\n      int g_sc = g_sidx & 3;\n");
      AppendReadPaddedFloatScalar(up_code, "      ", "gs", "gate_s", "g_sidx",
                                  "g_sc");
      if (has_gate_zp) {
        AppendReadPaddedFloatScalar(up_code, "      ", "gzp", "gate_zp",
                                    "g_sidx", "g_sc");
      }
      absl::StrAppend(up_code, "      int u_sidx = ",
                      ScaleBlockIndexExpr("blk_idx", up_s_div),
                      ";\n      int u_sc = u_sidx & 3;\n");
      AppendReadPaddedFloatScalar(up_code, "      ", "us", "up_s", "u_sidx",
                                  "u_sc");
      if (has_up_zp) {
        AppendReadPaddedFloatScalar(up_code, "      ", "uzp", "up_zp", "u_sidx",
                                    "u_sc");
      }
    }
    absl::StrAppend(up_code, "      int4 gq = args.gate_w.Read(blk_idx);\n",
                    "      int4 uq = args.up_w.Read(blk_idx);\n");
    AppendInt4Block32DequantDot(up_code, "      ", g_acc, "gq", "gs",
                                has_gate_zp ? "gzp" : "", &gpu_info,
                                use_opencl_bitmask);
    AppendInt4Block32DequantDot(up_code, "      ", u_acc, "uq", "us",
                                has_up_zp ? "uzp" : "", &gpu_info,
                                use_opencl_bitmask);
    absl::StrAppend(up_code, "    }\n");
  }
}

// High-reuse decode `moe_up_swiglu` for `kInt4Block32`: stages pre-deinter-
// leaved `x` once per 128-thread workgroup (8 output slices x 16 K-lanes) into
// bank-conflict-free SoA `__local` buffers (`x_even[c * blocks + b]`,
// `x_odd[c * blocks + b]`, and `x_sum_s[b]`), eliminating redundant global `x`
// reads and per-iteration deinterleaving across all 8 output-slice groups.
void AddSmemDecodeMoeUpInt4Op(SparseMoeLowering& m, bool use_opencl_bitmask,
                              bool fuse_router_topk = false) {
  MlDriftBuildContext& ctx = m.ctx;
  const SparseMoeGatedMlpOperation& data = m.data;
  const ml_drift::GpuInfo& gpu_info = m.gpu_info;
  const int batch = m.batch;
  const int seq_len = m.seq_len;
  const int hidden_size = m.hidden_size;
  const int moe_inter = m.moe_inter;
  const int top_k = m.top_k;
  const int inter_slices = m.inter_slices;
  const MlDriftTensorHandle& input = m.input;
  const MlDriftTensorHandle& sel_idx = m.sel_idx;
  const MlDriftTensorHandle& sel_w = m.sel_w;
  const MlDriftTensorHandle& exp_hidden = m.exp_hidden;
  const MoeConstantWeightHandles& gate_exps = m.gate_exps;
  const MoeConstantWeightHandles& up_exps = m.up_exps;

  const int blocks_per_row = hidden_size / 32;
  const int up_groups_x = (inter_slices + 7) / 8;
  auto up_op = std::make_unique<FixedWorkgroupOp>(
      ml_drift::int3(up_groups_x * 128, top_k, seq_len * batch),
      ml_drift::int3(128, 1, 1));
  up_op->AddSrcTensor("x", input.tensor_desc);
  std::vector<MlDriftTensorHandle> up_srcs = {input};
  if (fuse_router_topk) {
    up_op->AddSrcTensor("logits", m.router_logits->tensor_desc);
    up_srcs.push_back(*m.router_logits);
    if (m.expert_bias_handle.has_value()) {
      up_op->AddSrcTensor("expert_bias", m.expert_bias_handle->tensor_desc);
      up_srcs.push_back(*m.expert_bias_handle);
    }
    if (m.per_expert_scale_handle.has_value()) {
      up_op->AddSrcTensor("per_expert_scale",
                          m.per_expert_scale_handle->tensor_desc);
      up_srcs.push_back(*m.per_expert_scale_handle);
    }
  } else {
    up_op->AddSrcTensor("sel_idx", sel_idx.tensor_desc);
    up_srcs.push_back(sel_idx);
  }
  up_op->AddSrcTensor("gate_w", gate_exps.weight_handle.tensor_desc);
  up_op->AddSrcTensor("up_w", up_exps.weight_handle.tensor_desc);
  up_srcs.push_back(gate_exps.weight_handle);
  up_srcs.push_back(up_exps.weight_handle);
  const bool has_gate_zp = gate_exps.zero_point_handle.has_value();
  const bool has_up_zp = up_exps.zero_point_handle.has_value();
  if (gate_exps.scale_handle.has_value()) {
    up_op->AddSrcTensor("gate_s", gate_exps.scale_handle->tensor_desc);
    up_op->AddSrcTensor("up_s", up_exps.scale_handle->tensor_desc);
    up_srcs.push_back(*gate_exps.scale_handle);
    up_srcs.push_back(*up_exps.scale_handle);
  }
  if (has_gate_zp) {
    up_op->AddSrcTensor("gate_zp", gate_exps.zero_point_handle->tensor_desc);
    up_srcs.push_back(*gate_exps.zero_point_handle);
  }
  if (has_up_zp) {
    up_op->AddSrcTensor("up_zp", up_exps.zero_point_handle->tensor_desc);
    up_srcs.push_back(*up_exps.zero_point_handle);
  }
  up_op->AddDstTensor("out", exp_hidden.tensor_desc);
  std::vector<MlDriftTensorHandle> up_dsts = {exp_hidden};
  if (fuse_router_topk) {
    up_op->AddDstTensor("sel_idx", sel_idx.tensor_desc);
    up_op->AddDstTensor("sel_w", sel_w.tensor_desc);
    up_dsts.push_back(sel_idx);
    up_dsts.push_back(sel_w);
    up_op->args_.AddInt("num_experts", m.num_experts);
    up_op->args_.AddInt("top_k", top_k);
    up_op->args_.AddInt("k_slices", m.k_slices);
    up_op->args_.AddFloat("norm_eps", data.norm_eps);
    up_op->args_.AddFloat("routed_scale", data.routed_scaling_factor);
  }
  up_op->args_.AddInt("inter_slices", inter_slices);
  up_op->args_.AddInt("moe_inter", moe_inter);
  up_op->args_.AddInt("blocks_per_row", blocks_per_row);

  const bool wave_up = SupportsExactWave32Shuffle(gpu_info);
  const bool need_x_sum = has_gate_zp || has_up_zp ||
                          (gpu_info.IsApiOpenCl() && use_opencl_bitmask);
  std::string up_code;
  if (wave_up) {
    up_code = "#pragma OPENCL EXTENSION ucl_wave_simd: enable\n";
  }
  if (gpu_info.IsApiOpenCl()) {
    absl::StrAppend(&up_code,
                    "__attribute__((reqd_work_group_size(128, 1, 1)))\n");
  }
  absl::StrAppend(&up_code,
                  "MAIN_FUNCTION($0) {\n"
                  "  int tid = ucl::GetLocalId<0>();\n"
                  "  int sub_row = tid / 16;\n"
                  "  int lane = tid % 16;\n"
                  "  int s_out = ucl::GetGroupId<0>() * 8 + sub_row;\n"
                  "  int k_slot = ucl::GetGroupId<1>();\n"
                  "  int linear_tb = ucl::GetGroupId<2>();\n"
                  "  int t = linear_tb / args.out.Batch();\n"
                  "  int B = linear_tb % args.out.Batch();\n"
                  "  args.sel_idx.SetBatchRef(B);\n"
                  "  args.out.SetBatchRef(B);\n",
                  fuse_router_topk ? "  args.logits.SetBatchRef(B);\n"
                                     "  args.sel_w.SetBatchRef(B);\n"
                                     "  threadgroup int tg_exp_id;\n"
                                   : "",
                  "  __local float4 x_even[", blocks_per_row * 4,
                  "];\n"
                  "  __local float4 x_odd[",
                  blocks_per_row * 4, "];\n");
  if (need_x_sum) {
    absl::StrAppend(&up_code, "  __local float x_sum_s[", blocks_per_row,
                    "];\n");
  }
  if (!wave_up) {
    absl::StrAppend(&up_code,
                    "  __local float4 g_red[128];\n"
                    "  __local float4 u_red[128];\n");
  }
  absl::StrAppend(
      &up_code,
      "  for (int b = tid; b < args.blocks_per_row; b += 128) {\n"
      "    int s_base = b * 8;\n"
      "    float4 x0 = ucl::Convert<float4>(args.x.Read(t, B, s_base + 0));\n"
      "    float4 x1 = ucl::Convert<float4>(args.x.Read(t, B, s_base + 1));\n"
      "    float4 x2 = ucl::Convert<float4>(args.x.Read(t, B, s_base + 2));\n"
      "    float4 x3 = ucl::Convert<float4>(args.x.Read(t, B, s_base + 3));\n"
      "    float4 x4 = ucl::Convert<float4>(args.x.Read(t, B, s_base + 4));\n"
      "    float4 x5 = ucl::Convert<float4>(args.x.Read(t, B, s_base + 5));\n"
      "    float4 x6 = ucl::Convert<float4>(args.x.Read(t, B, s_base + 6));\n"
      "    float4 x7 = ucl::Convert<float4>(args.x.Read(t, B, s_base + 7));\n"
      "    x_even[0 * ",
      blocks_per_row,
      " + b] = ucl::Init<float4>(x0.x, x0.z, x1.x, x1.z);\n"
      "    x_odd[0 * ",
      blocks_per_row,
      " + b] = ucl::Init<float4>(x0.y, x0.w, x1.y, x1.w);\n"
      "    x_even[1 * ",
      blocks_per_row,
      " + b] = ucl::Init<float4>(x2.x, x2.z, x3.x, x3.z);\n"
      "    x_odd[1 * ",
      blocks_per_row,
      " + b] = ucl::Init<float4>(x2.y, x2.w, x3.y, x3.w);\n"
      "    x_even[2 * ",
      blocks_per_row,
      " + b] = ucl::Init<float4>(x4.x, x4.z, x5.x, x5.z);\n"
      "    x_odd[2 * ",
      blocks_per_row,
      " + b] = ucl::Init<float4>(x4.y, x4.w, x5.y, x5.w);\n"
      "    x_even[3 * ",
      blocks_per_row,
      " + b] = ucl::Init<float4>(x6.x, x6.z, x7.x, x7.z);\n"
      "    x_odd[3 * ",
      blocks_per_row, " + b] = ucl::Init<float4>(x6.y, x6.w, x7.y, x7.w);\n");
  if (need_x_sum) {
    absl::StrAppend(
        &up_code,
        "    float4 x_s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));\n"
        "    x_sum_s[b] = (x_s4.x + x_s4.y) + (x_s4.z + x_s4.w);\n");
  }
  absl::StrAppend(&up_code, "  }\n");
  if (fuse_router_topk) {
    absl::StrAppend(&up_code,
                    "  if (tid < 32) {\n"
                    "    int sg_lane = tid;\n",
                    EmitMetalWave32TopKRegisters(data, m.num_experts, "sg_lane",
                                                 m.scalar_router_logits),
                    "    int e_sel = simd_shuffle(my_idx, ushort(k_slot));\n"
                    "    if (sg_lane == 0) tg_exp_id = e_sel;\n"
                    "    if (ucl::GetGroupId<0>() == 0 && k_slot == 0) {\n"
                    "      for (int ks = 0; ks < args.k_slices; ++ks) {\n"
                    "        int k0 = ks * 4;\n"
                    "        int i0 = simd_shuffle(my_idx, ushort(k0 + 0));\n"
                    "        int i1 = simd_shuffle(my_idx, ushort(k0 + 1));\n"
                    "        int i2 = simd_shuffle(my_idx, ushort(k0 + 2));\n"
                    "        int i3 = simd_shuffle(my_idx, ushort(k0 + 3));\n"
                    "        float w0 = simd_shuffle(my_w, ushort(k0 + 0));\n"
                    "        float w1 = simd_shuffle(my_w, ushort(k0 + 1));\n"
                    "        float w2 = simd_shuffle(my_w, ushort(k0 + 2));\n"
                    "        float w3 = simd_shuffle(my_w, ushort(k0 + 3));\n"
                    "        if (sg_lane == 0) {\n"
                    "          int4 iv = ucl::Init<int4>(i0, i1, i2, i3);\n"
                    "          float4 wv = ucl::Init<float4>(w0, w1, w2, w3);\n"
                    "          { args.sel_idx::type lrt_wv = "
                    "ucl::Convert<args.sel_idx::type>(iv); "
                    "args.sel_idx.Write(lrt_wv, t, 0, ks); }\n"
                    "          { args.sel_w::type lrt_wv = "
                    "ucl::Convert<args.sel_w::type>(wv); "
                    "args.sel_w.Write(lrt_wv, t, 0, ks); }\n"
                    "        }\n"
                    "      }\n"
                    "    }\n"
                    "  }\n"
                    "  ucl::SyncThreads<WorkGroup, Local>();\n"
                    "  int exp_id = tg_exp_id;\n");
  } else {
    absl::StrAppend(&up_code,
                    "  ucl::SyncThreads<WorkGroup, Local>();\n"
                    "  int4 idx_vec = args.sel_idx.Read(t, 0, k_slot / 4);\n"
                    "  int kc = k_slot % 4;\n"
                    "  int exp_id = idx_vec.w;\n"
                    "  if (kc == 0) {\n"
                    "    exp_id = idx_vec.x;\n"
                    "  } else if (kc == 1) {\n"
                    "    exp_id = idx_vec.y;\n"
                    "  } else if (kc == 2) {\n"
                    "    exp_id = idx_vec.z;\n"
                    "  }\n");
  }
  absl::StrAppend(
      &up_code,
      "  int r0 = exp_id * args.moe_inter + min(s_out, args.inter_slices - "
      "1) * 4;\n"
      "  float g0 = 0.0f; float g1 = 0.0f; float g2 = 0.0f; float g3 = 0.0f;\n"
      "  float u0 = 0.0f; float u1 = 0.0f; float u2 = 0.0f; float u3 = 0.0f;\n"
      "  for (int b = lane; b < args.blocks_per_row; b += 16) {\n"
      "    float4 xe0 = x_even[0 * ",
      blocks_per_row,
      " + b];\n"
      "    float4 xo0 = x_odd[0 * ",
      blocks_per_row,
      " + b];\n"
      "    float4 xe1 = x_even[1 * ",
      blocks_per_row,
      " + b];\n"
      "    float4 xo1 = x_odd[1 * ",
      blocks_per_row,
      " + b];\n"
      "    float4 xe2 = x_even[2 * ",
      blocks_per_row,
      " + b];\n"
      "    float4 xo2 = x_odd[2 * ",
      blocks_per_row,
      " + b];\n"
      "    float4 xe3 = x_even[3 * ",
      blocks_per_row,
      " + b];\n"
      "    float4 xo3 = x_odd[3 * ",
      blocks_per_row, " + b];\n");
  if (need_x_sum) {
    absl::StrAppend(&up_code, "    float x_sum = x_sum_s[b];\n");
  }
  const int gate_s_div = std::max(1, gate_exps.scale_blocks_per_group);
  const int up_s_div = std::max(1, up_exps.scale_blocks_per_group);
  AppendInt4Block32Up4Rows(&up_code, gpu_info, gate_s_div, up_s_div,
                           has_gate_zp, has_up_zp, use_opencl_bitmask);
  absl::StrAppend(&up_code, "  }\n");

  if (wave_up) {
    absl::StrAppend(&up_code,
                    "  float4 gv = ucl::Init<float4>(g0, g1, g2, g3);\n"
                    "  float4 uv = ucl::Init<float4>(u0, u1, u2, u3);\n"
                    "  gv += ucl::WaveShuffleXor(gv, 8u);\n"
                    "  uv += ucl::WaveShuffleXor(uv, 8u);\n"
                    "  gv += ucl::WaveShuffleXor(gv, 4u);\n"
                    "  uv += ucl::WaveShuffleXor(uv, 4u);\n"
                    "  gv += ucl::WaveShuffleXor(gv, 2u);\n"
                    "  uv += ucl::WaveShuffleXor(uv, 2u);\n"
                    "  gv += ucl::WaveShuffleXor(gv, 1u);\n"
                    "  uv += ucl::WaveShuffleXor(uv, 1u);\n"
                    "  if (lane == 0 && s_out < args.inter_slices) {\n");
  } else {
    absl::StrAppend(&up_code,
                    "  g_red[tid] = ucl::Init<float4>(g0, g1, g2, g3);\n"
                    "  u_red[tid] = ucl::Init<float4>(u0, u1, u2, u3);\n"
                    "  ucl::SyncThreads<WorkGroup, Local>();\n"
                    "  for (int stride = 8; stride > 0; stride >>= 1) {\n"
                    "    if (lane < stride) {\n"
                    "      g_red[tid] += g_red[tid + stride];\n"
                    "      u_red[tid] += u_red[tid + stride];\n"
                    "    }\n"
                    "    ucl::SyncThreads<WorkGroup, Local>();\n"
                    "  }\n"
                    "  if (lane == 0 && s_out < args.inter_slices) {\n"
                    "    float4 gv = g_red[tid];\n"
                    "    float4 uv = u_red[tid];\n");
  }
  absl::StrAppend(&up_code, EmitGatedActivation(data.use_gelu, "    "));
  absl::StrAppend(
      &up_code,
      "    float4 res = act * uv;\n"
      "    { args.out::type lrt_wv = ucl::Convert<args.out::type>(res); "
      "args.out.Write(lrt_wv, t, k_slot, s_out); }\n"
      "  }\n"
      "}\n");
  if (wave_up) ResolveWaveSimd(gpu_info, &up_code);
  up_op->code_ = std::move(up_code);
  ctx.gpu_model_builder->AddGpuOperation(up_srcs, up_dsts, std::move(up_op),
                                         "moe_up_swiglu");
}

// High-reuse 2-slice (8-row) decode `moe_down_accum` for `kInt4Block32`:
// 8 K-lanes x 4 groups per 32-lane warp (8 output slices per 256-thread WG),
// doubling activation `hidden` register reuse and halving workgroup count and
// `sel_idx`/`sel_w` reads, with a single fused reduction pass and vectorized
// `moeb256` scale loads.
void AddFused2SliceDecodeMoeDownInt4Op(SparseMoeLowering& m,
                                       bool use_opencl_bitmask) {
  MlDriftBuildContext& ctx = m.ctx;
  const ml_drift::GpuInfo& gpu_info = m.gpu_info;
  const int batch = m.batch;
  const int seq_len = m.seq_len;
  const int hidden_size = m.hidden_size;
  const int moe_inter = m.moe_inter;
  const int top_k = m.top_k;
  const int d_slices = m.d_slices;
  const MlDriftTensorHandle& out = m.out;
  const MlDriftTensorHandle& sel_idx = m.sel_idx;
  const MlDriftTensorHandle& sel_w = m.sel_w;
  const MlDriftTensorHandle& exp_hidden = m.exp_hidden;
  const MoeConstantWeightHandles& down_exps = m.down_exps;

  const int down_groups_x = (d_slices + 7) / 8;
  auto down_op = std::make_unique<FixedWorkgroupOp>(
      ml_drift::int3(down_groups_x * 256, seq_len * batch, 1),
      ml_drift::int3(256, 1, 1));
  down_op->AddSrcTensor("hidden", exp_hidden.tensor_desc);
  down_op->AddSrcTensor("sel_idx", sel_idx.tensor_desc);
  down_op->AddSrcTensor("sel_w", sel_w.tensor_desc);
  down_op->AddSrcTensor("down_w", down_exps.weight_handle.tensor_desc);
  std::vector<MlDriftTensorHandle> down_srcs = {exp_hidden, sel_idx, sel_w,
                                                down_exps.weight_handle};
  const bool has_down_zp = down_exps.zero_point_handle.has_value();
  if (down_exps.scale_handle.has_value()) {
    down_op->AddSrcTensor("down_s", down_exps.scale_handle->tensor_desc);
    down_srcs.push_back(*down_exps.scale_handle);
  }
  if (has_down_zp) {
    down_op->AddSrcTensor("down_zp", down_exps.zero_point_handle->tensor_desc);
    down_srcs.push_back(*down_exps.zero_point_handle);
  }
  down_op->AddDstTensor("out", out.tensor_desc);
  const int blocks_per_row = moe_inter / 32;
  down_op->args_.AddInt("d_slices", d_slices);
  down_op->args_.AddInt("hidden_size", hidden_size);
  down_op->args_.AddInt("top_k", top_k);
  down_op->args_.AddInt("blocks_per_row", blocks_per_row);

  const bool wave_down = SupportsExactWave32Shuffle(gpu_info);
  const bool fp_int4_unpack = gpu_info.IsApiMetal() || gpu_info.IsApiOpenCl();
  const bool need_x_sum =
      has_down_zp || (gpu_info.IsApiOpenCl() && use_opencl_bitmask);
  const int down_s_div = std::max(1, down_exps.scale_blocks_per_group);
  const bool vec2_scales =
      (down_s_div == 8 && blocks_per_row == 16 && !has_down_zp);

  std::string down_code;
  if (wave_down) {
    down_code = "#pragma OPENCL EXTENSION ucl_wave_simd: enable\n";
  }
  if (gpu_info.IsApiOpenCl()) {
    absl::StrAppend(&down_code,
                    "__attribute__((reqd_work_group_size(256, 1, 1)))\n");
  }
  absl::StrAppend(&down_code,
                  "MAIN_FUNCTION($0) {\n"
                  "  int tid = ucl::GetLocalId<0>();\n"
                  "  int kg = tid / 32;\n"
                  "  int t32 = tid % 32;\n"
                  "  int sub_row = t32 / 8;\n"
                  "  int lane = t32 % 8;\n"
                  "  int s_d0 = ucl::GetGroupId<0>() * 8 + sub_row * 2;\n"
                  "  int s_d1 = s_d0 + 1;\n"
                  "  int linear_tb = ucl::GetGroupId<1>();\n"
                  "  int t = linear_tb / args.hidden.Batch();\n"
                  "  int B = linear_tb % args.hidden.Batch();\n"
                  "  args.hidden.SetBatchRef(B);\n"
                  "  args.sel_idx.SetBatchRef(B);\n"
                  "  args.sel_w.SetBatchRef(B);\n");
  if (wave_down) {
    absl::StrAppend(&down_code, "  __local float4 acc_red[64];\n");
  } else {
    absl::StrAppend(&down_code,
                    "  __local float4 acc_red0[256];\n"
                    "  __local float4 acc_red1[256];\n");
  }
  absl::StrAppend(
      &down_code,
      "  float4 total_acc0 = ucl::Init<float4>(0.0f);\n"
      "  float4 total_acc1 = ucl::Init<float4>(0.0f);\n"
      "  int d_clamped0 = min(s_d0, args.d_slices - 1) * 4;\n"
      "  int d_clamped1 = min(s_d1, args.d_slices - 1) * 4;\n"
      "  for (int k_slot = kg; k_slot < args.top_k; k_slot += 8) {\n"
      "    int4 idx_vec = args.sel_idx.Read(t, 0, k_slot / 4);\n"
      "    float4 w_vec = "
      "ucl::Convert<float4>(args.sel_w.Read(t, 0, k_slot / 4));\n"
      "    int kc = k_slot % 4;\n"
      "    int exp_id = idx_vec.w;\n"
      "    float wk = w_vec.w;\n"
      "    if (kc == 0) {\n"
      "      exp_id = idx_vec.x;\n"
      "      wk = w_vec.x;\n"
      "    } else if (kc == 1) {\n"
      "      exp_id = idx_vec.y;\n"
      "      wk = w_vec.y;\n"
      "    } else if (kc == 2) {\n"
      "      exp_id = idx_vec.z;\n"
      "      wk = w_vec.z;\n"
      "    }\n"
      "    int r0 = exp_id * args.hidden_size + d_clamped0;\n"
      "    int r1 = exp_id * args.hidden_size + d_clamped1;\n"
      "    float d0 = 0.0f; float d1 = 0.0f; float d2 = 0.0f; float d3 = "
      "0.0f;\n"
      "    float d4 = 0.0f; float d5 = 0.0f; float d6 = 0.0f; float d7 = "
      "0.0f;\n"
      "    for (int b = lane; b < args.blocks_per_row; b += 8) {\n"
      "      int s_base = b * 8;\n"
      "      float4 x0 = ucl::Convert<float4>(args.hidden.Read(t, k_slot, "
      "s_base + 0));\n"
      "      float4 x1 = ucl::Convert<float4>(args.hidden.Read(t, k_slot, "
      "s_base + 1));\n"
      "      float4 x2 = ucl::Convert<float4>(args.hidden.Read(t, k_slot, "
      "s_base + 2));\n"
      "      float4 x3 = ucl::Convert<float4>(args.hidden.Read(t, k_slot, "
      "s_base + 3));\n"
      "      float4 x4 = ucl::Convert<float4>(args.hidden.Read(t, k_slot, "
      "s_base + 4));\n"
      "      float4 x5 = ucl::Convert<float4>(args.hidden.Read(t, k_slot, "
      "s_base + 5));\n"
      "      float4 x6 = ucl::Convert<float4>(args.hidden.Read(t, k_slot, "
      "s_base + 6));\n"
      "      float4 x7 = ucl::Convert<float4>(args.hidden.Read(t, k_slot, "
      "s_base + 7));\n");
  if (need_x_sum) {
    absl::StrAppend(
        &down_code,
        "      float4 x_s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + "
        "x7));\n"
        "      float x_sum = (x_s4.x + x_s4.y) + (x_s4.z + x_s4.w);\n");
  }
  if (fp_int4_unpack) {
    AppendDeinterleaveX0To7(&down_code, "      ");
  }
  auto emit_4rows = [&](const char* r_base, int acc_base) {
    if (vec2_scales) {
      absl::StrAppend(
          &down_code, "      {\n",
          "        float4 ds01 = ucl::Convert<float4>(args.down_s.Read((",
          r_base,
          ") / 2 + 0));\n"
          "        float4 ds23 = ucl::Convert<float4>(args.down_s.Read((",
          r_base,
          ") / 2 + 1));\n"
          "        int hi_s = b >> 3;\n"
          "        float ds_0 = hi_s != 0 ? ds01.y : ds01.x;\n"
          "        float ds_1 = hi_s != 0 ? ds01.w : ds01.z;\n"
          "        float ds_2 = hi_s != 0 ? ds23.y : ds23.x;\n"
          "        float ds_3 = hi_s != 0 ? ds23.w : ds23.z;\n"
          "        int4 dq0 = args.down_w.Read((",
          r_base,
          " + 0) * 16 + b);\n"
          "        int4 dq1 = args.down_w.Read((",
          r_base,
          " + 1) * 16 + b);\n"
          "        int4 dq2 = args.down_w.Read((",
          r_base,
          " + 2) * 16 + b);\n"
          "        int4 dq3 = args.down_w.Read((",
          r_base, " + 3) * 16 + b);\n");
      for (int m = 0; m < 4; ++m) {
        AppendInt4Block32DequantDot(
            &down_code, "        ", absl::StrCat("d", acc_base + m),
            absl::StrCat("dq", m), absl::StrCat("ds_", m), "", &gpu_info,
            use_opencl_bitmask);
      }
      absl::StrAppend(&down_code, "      }\n");
      return;
    }
    for (int m = 0; m < 4; ++m) {
      const std::string d_acc = absl::StrCat("d", acc_base + m);
      absl::StrAppend(&down_code, "      {\n", "        int blk_idx = (",
                      r_base, " + ", m, ") * args.blocks_per_row + b;\n");
      if (down_s_div == 1) {
        absl::StrAppend(&down_code, "        int sc = blk_idx & 3;\n");
        AppendReadPaddedFloatScalar(&down_code, "        ", "ds", "down_s",
                                    "blk_idx", "sc");
        if (has_down_zp) {
          AppendReadPaddedFloatScalar(&down_code, "        ", "dzp", "down_zp",
                                      "blk_idx", "sc");
        }
      } else {
        const std::string d_expr = ScaleBlockIndexExpr("blk_idx", down_s_div);
        absl::StrAppend(&down_code, "        int d_sidx = ", d_expr,
                        ";\n        int d_sc = d_sidx & 3;\n");
        AppendReadPaddedFloatScalar(&down_code, "        ", "ds", "down_s",
                                    "d_sidx", "d_sc");
        if (has_down_zp) {
          AppendReadPaddedFloatScalar(&down_code, "        ", "dzp", "down_zp",
                                      "d_sidx", "d_sc");
        }
      }
      absl::StrAppend(&down_code,
                      "        int4 dq = args.down_w.Read(blk_idx);\n");
      AppendInt4Block32DequantDot(&down_code, "        ", d_acc, "dq", "ds",
                                  has_down_zp ? "dzp" : "", &gpu_info,
                                  use_opencl_bitmask);
      absl::StrAppend(&down_code, "      }\n");
    }
  };
  emit_4rows("r0", 0);
  emit_4rows("r1", 4);
  absl::StrAppend(&down_code,
                  "    }\n"
                  "    total_acc0 += wk * ucl::Init<float4>(d0, d1, d2, d3);\n"
                  "    total_acc1 += wk * ucl::Init<float4>(d4, d5, d6, d7);\n"
                  "  }\n");

  if (wave_down) {
    absl::StrAppend(
        &down_code,
        "  total_acc0 += ucl::WaveShuffleXor(total_acc0, 4u);\n"
        "  total_acc1 += ucl::WaveShuffleXor(total_acc1, 4u);\n"
        "  total_acc0 += ucl::WaveShuffleXor(total_acc0, 2u);\n"
        "  total_acc1 += ucl::WaveShuffleXor(total_acc1, 2u);\n"
        "  total_acc0 += ucl::WaveShuffleXor(total_acc0, 1u);\n"
        "  total_acc1 += ucl::WaveShuffleXor(total_acc1, 1u);\n"
        "  if (lane == 0) {\n"
        "    acc_red[kg * 8 + sub_row * 2 + 0] = total_acc0;\n"
        "    acc_red[kg * 8 + sub_row * 2 + 1] = total_acc1;\n"
        "  }\n"
        "  ucl::SyncThreads<WorkGroup, Local>();\n"
        "  if (kg == 0 && lane == 0) {\n"
        "    if (s_d0 < args.d_slices) {\n"
        "      float4 res0 = acc_red[sub_row * 2 + 0];\n"
        "      for (int g = 1; g < 8; ++g) {\n"
        "        res0 += acc_red[g * 8 + sub_row * 2 + 0];\n"
        "      }\n"
        "      { args.out::type lrt_wv = ucl::Convert<args.out::type>(res0); "
        "args.out.Write(lrt_wv, t, B, s_d0); }\n"
        "    }\n"
        "    if (s_d1 < args.d_slices) {\n"
        "      float4 res1 = acc_red[sub_row * 2 + 1];\n"
        "      for (int g = 1; g < 8; ++g) {\n"
        "        res1 += acc_red[g * 8 + sub_row * 2 + 1];\n"
        "      }\n"
        "      { args.out::type lrt_wv = ucl::Convert<args.out::type>(res1); "
        "args.out.Write(lrt_wv, t, B, s_d1); }\n"
        "    }\n"
        "  }\n"
        "}\n");
    ResolveWaveSimd(gpu_info, &down_code);
  } else {
    absl::StrAppend(
        &down_code,
        "  acc_red0[tid] = total_acc0;\n"
        "  acc_red1[tid] = total_acc1;\n"
        "  ucl::SyncThreads<WorkGroup, Local>();\n"
        "  for (int stride = 4; stride > 0; stride >>= 1) {\n"
        "    if (lane < stride) {\n"
        "      acc_red0[tid] += acc_red0[tid + stride];\n"
        "      acc_red1[tid] += acc_red1[tid + stride];\n"
        "    }\n"
        "    ucl::SyncThreads<WorkGroup, Local>();\n"
        "  }\n"
        "  if (kg == 0 && lane == 0) {\n"
        "    if (s_d0 < args.d_slices) {\n"
        "      float4 res0 = acc_red0[tid];\n"
        "      for (int g = 1; g < 8; ++g) {\n"
        "        res0 += acc_red0[g * 32 + tid];\n"
        "      }\n"
        "      { args.out::type lrt_wv = ucl::Convert<args.out::type>(res0); "
        "args.out.Write(lrt_wv, t, B, s_d0); }\n"
        "    }\n"
        "    if (s_d1 < args.d_slices) {\n"
        "      float4 res1 = acc_red1[tid];\n"
        "      for (int g = 1; g < 8; ++g) {\n"
        "        res1 += acc_red1[g * 32 + tid];\n"
        "      }\n"
        "      { args.out::type lrt_wv = ucl::Convert<args.out::type>(res1); "
        "args.out.Write(lrt_wv, t, B, s_d1); }\n"
        "    }\n"
        "  }\n"
        "}\n");
  }
  down_op->code_ = std::move(down_code);
  ctx.gpu_model_builder->AddGpuOperation(down_srcs, {out}, std::move(down_op),
                                         "moe_down_accum");
}

// --------------------------------------------------------------------------
// Kernel 2: Selected-Expert Gate + Up Projections + SwiGLU / GeGLU
//   16 threads per output slice (4 output rows), 4 output slices per
//   64-thread workgroup.
// --------------------------------------------------------------------------
void AddDecodeMoeUpOp(SparseMoeLowering& m, bool fuse_router_topk = false) {
  // Keep `seq_len >= 2` aligned with `AddDecodeMoeUpDedupOp`'s signed-nibble
  // unpack so `batch > 1` fallback matches `batch == 1` dedup within 1e-4.
  const bool use_opencl_bitmask =
      m.seq_len == 1 &&
      UseDecodeMoeEnvDefaultTrue("LRT_MOE_INT4_BITMASK_UNPACK");
  // Keep `__local` staging within 16 KiB on non-Wave32 targets (`g_red` +
  // `u_red` + `x_sum_s` add ~4.5 KiB on top of `x_even`/`x_odd`).
  const int max_smem_hidden =
      SupportsExactWave32Shuffle(m.gpu_info) ? 4096 : 2048;
  if ((m.gpu_info.IsApiMetal() || m.gpu_info.IsApiOpenCl()) &&
      UseDecodeMoeEnvDefaultTrue("LRT_MOE_DECODE_SMEM_UP") &&
      m.gate_exps.mode == MoeWeightMode::kInt4Block32 &&
      m.up_exps.mode == MoeWeightMode::kInt4Block32 &&
      m.hidden_size <= max_smem_hidden && m.inter_slices >= 16) {
    AddSmemDecodeMoeUpInt4Op(m, use_opencl_bitmask, fuse_router_topk);
    return;
  }
  MlDriftBuildContext& ctx = m.ctx;
  const SparseMoeGatedMlpOperation& data = m.data;
  const ml_drift::GpuInfo& gpu_info = m.gpu_info;
  const int batch = m.batch;
  const int seq_len = m.seq_len;
  const int hidden_size = m.hidden_size;
  const int moe_inter = m.moe_inter;
  const int num_experts = m.num_experts;
  const int top_k = m.top_k;
  const int d_slices = m.d_slices;
  const int inter_slices = m.inter_slices;
  const int k_slices = m.k_slices;
  const MlDriftTensorHandle& input = m.input;
  const MlDriftTensorHandle& sel_idx = m.sel_idx;
  const MlDriftTensorHandle& sel_w = m.sel_w;
  const MlDriftTensorHandle& exp_hidden = m.exp_hidden;
  const MoeConstantWeightHandles& gate_exps = m.gate_exps;
  const MoeConstantWeightHandles& up_exps = m.up_exps;
  const int up_groups_x = (inter_slices + 3) / 4;
  auto up_op = std::make_unique<FixedWorkgroupOp>(
      ml_drift::int3(up_groups_x * 64, top_k, seq_len * batch),
      ml_drift::int3(64, 1, 1));
  up_op->AddSrcTensor("x", input.tensor_desc);
  std::vector<MlDriftTensorHandle> up_srcs = {input};
  if (fuse_router_topk) {
    up_op->AddSrcTensor("logits", m.router_logits->tensor_desc);
    up_srcs.push_back(*m.router_logits);
    if (m.expert_bias_handle.has_value()) {
      up_op->AddSrcTensor("expert_bias", m.expert_bias_handle->tensor_desc);
      up_srcs.push_back(*m.expert_bias_handle);
    }
    if (m.per_expert_scale_handle.has_value()) {
      up_op->AddSrcTensor("per_expert_scale",
                          m.per_expert_scale_handle->tensor_desc);
      up_srcs.push_back(*m.per_expert_scale_handle);
    }
  } else {
    up_op->AddSrcTensor("sel_idx", sel_idx.tensor_desc);
    up_srcs.push_back(sel_idx);
  }
  up_op->AddSrcTensor("gate_w", gate_exps.weight_handle.tensor_desc);
  up_op->AddSrcTensor("up_w", up_exps.weight_handle.tensor_desc);
  up_srcs.push_back(gate_exps.weight_handle);
  up_srcs.push_back(up_exps.weight_handle);
  const bool has_gate_zp = gate_exps.zero_point_handle.has_value();
  const bool has_up_zp = up_exps.zero_point_handle.has_value();
  if (gate_exps.scale_handle.has_value()) {
    up_op->AddSrcTensor("gate_s", gate_exps.scale_handle->tensor_desc);
    up_op->AddSrcTensor("up_s", up_exps.scale_handle->tensor_desc);
    up_srcs.push_back(*gate_exps.scale_handle);
    up_srcs.push_back(*up_exps.scale_handle);
  }
  if (has_gate_zp) {
    up_op->AddSrcTensor("gate_zp", gate_exps.zero_point_handle->tensor_desc);
    up_srcs.push_back(*gate_exps.zero_point_handle);
  }
  if (has_up_zp) {
    up_op->AddSrcTensor("up_zp", up_exps.zero_point_handle->tensor_desc);
    up_srcs.push_back(*up_exps.zero_point_handle);
  }
  up_op->AddDstTensor("out", exp_hidden.tensor_desc);
  std::vector<MlDriftTensorHandle> up_dsts = {exp_hidden};
  if (fuse_router_topk) {
    up_op->AddDstTensor("sel_idx", sel_idx.tensor_desc);
    up_op->AddDstTensor("sel_w", sel_w.tensor_desc);
    up_dsts.push_back(sel_idx);
    up_dsts.push_back(sel_w);
    up_op->args_.AddInt("num_experts", num_experts);
    up_op->args_.AddInt("top_k", top_k);
    up_op->args_.AddInt("k_slices", k_slices);
    up_op->args_.AddFloat("norm_eps", data.norm_eps);
    up_op->args_.AddFloat("routed_scale", data.routed_scaling_factor);
  }
  up_op->args_.AddInt("d_slices", d_slices);
  up_op->args_.AddInt("inter_slices", inter_slices);
  up_op->args_.AddInt("moe_inter", moe_inter);

  const bool wave_up = SupportsExactWave32Shuffle(gpu_info);
  const bool fp_int4_unpack = gpu_info.IsApiMetal() || gpu_info.IsApiOpenCl();
  std::string up_code;
  if (wave_up) {
    up_code = "#pragma OPENCL EXTENSION ucl_wave_simd: enable\n";
  }
  if (gpu_info.IsApiOpenCl()) {
    absl::StrAppend(&up_code,
                    "__attribute__((reqd_work_group_size(64, 1, 1)))\n");
  }
  absl::StrAppend(&up_code,
                  "MAIN_FUNCTION($0) {\n"
                  "  int tid = ucl::GetLocalId<0>();\n"
                  "  int sub_row = tid / 16;\n"
                  "  int lane = tid % 16;\n"
                  "  int s_out = ucl::GetGroupId<0>() * 4 + sub_row;\n"
                  "  int k_slot = ucl::GetGroupId<1>();\n"
                  "  int linear_tb = ucl::GetGroupId<2>();\n"
                  "  int t = linear_tb / args.out.Batch();\n"
                  "  int B = linear_tb % args.out.Batch();\n"
                  "  args.sel_idx.SetBatchRef(B);\n"
                  "  args.out.SetBatchRef(B);\n",
                  wave_up ? ""
                          : "  __local float4 g_red[64];\n"
                            "  __local float4 u_red[64];\n");
  if (fuse_router_topk) {
    absl::StrAppend(&up_code,
                    "  args.logits.SetBatchRef(B);\n"
                    "  args.sel_w.SetBatchRef(B);\n"
                    "  threadgroup int tg_exp_id;\n"
                    "  if (tid < 32) {\n"
                    "    int sg_lane = tid;\n",
                    EmitMetalWave32TopKRegisters(data, num_experts, "sg_lane",
                                                 m.scalar_router_logits),
                    "    int e_sel = simd_shuffle(my_idx, ushort(k_slot));\n"
                    "    if (sg_lane == 0) tg_exp_id = e_sel;\n"
                    "    if (ucl::GetGroupId<0>() == 0 && k_slot == 0) {\n"
                    "      for (int ks = 0; ks < args.k_slices; ++ks) {\n"
                    "        int k0 = ks * 4;\n"
                    "        int i0 = simd_shuffle(my_idx, ushort(k0 + 0));\n"
                    "        int i1 = simd_shuffle(my_idx, ushort(k0 + 1));\n"
                    "        int i2 = simd_shuffle(my_idx, ushort(k0 + 2));\n"
                    "        int i3 = simd_shuffle(my_idx, ushort(k0 + 3));\n"
                    "        float w0 = simd_shuffle(my_w, ushort(k0 + 0));\n"
                    "        float w1 = simd_shuffle(my_w, ushort(k0 + 1));\n"
                    "        float w2 = simd_shuffle(my_w, ushort(k0 + 2));\n"
                    "        float w3 = simd_shuffle(my_w, ushort(k0 + 3));\n"
                    "        if (sg_lane == 0) {\n"
                    "          int4 iv = ucl::Init<int4>(i0, i1, i2, i3);\n"
                    "          float4 wv = ucl::Init<float4>(w0, w1, w2, w3);\n"
                    "          { args.sel_idx::type lrt_wv = "
                    "ucl::Convert<args.sel_idx::type>(iv); "
                    "args.sel_idx.Write(lrt_wv, t, 0, ks); }\n"
                    "          { args.sel_w::type lrt_wv = "
                    "ucl::Convert<args.sel_w::type>(wv); "
                    "args.sel_w.Write(lrt_wv, t, 0, ks); }\n"
                    "        }\n"
                    "      }\n"
                    "    }\n"
                    "  }\n"
                    "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                    "  int exp_id = tg_exp_id;\n");
  } else {
    absl::StrAppend(&up_code,
                    "  int4 idx_vec = args.sel_idx.Read(t, 0, k_slot / 4);\n"
                    "  int kc = k_slot % 4;\n"
                    "  int exp_id = idx_vec.w;\n"
                    "  if (kc == 0) {\n"
                    "    exp_id = idx_vec.x;\n"
                    "  } else if (kc == 1) {\n"
                    "    exp_id = idx_vec.y;\n"
                    "  } else if (kc == 2) {\n"
                    "    exp_id = idx_vec.z;\n"
                    "  }\n");
  }
  absl::StrAppend(&up_code,
                  "  int r0 = exp_id * args.moe_inter + min(s_out, "
                  "args.inter_slices - 1) * 4;\n"
                  "  float g0 = 0.0f; float g1 = 0.0f; float g2 = 0.0f; "
                  "float g3 = 0.0f;\n"
                  "  float u0 = 0.0f; float u1 = 0.0f; float u2 = 0.0f; "
                  "float u3 = 0.0f;\n");

  if (gate_exps.mode == MoeWeightMode::kInt4Block32) {
    const int blocks_per_row = hidden_size / 32;
    up_op->args_.AddInt("blocks_per_row", blocks_per_row);
    absl::StrAppend(
        &up_code,
        "  for (int b = lane; b < args.blocks_per_row; b += 16) {\n"
        "    int s_base = b * 8;\n"
        "    float4 x0 = ucl::Convert<float4>(args.x.Read(t, B, s_base + "
        "0));\n"
        "    float4 x1 = ucl::Convert<float4>(args.x.Read(t, B, s_base + "
        "1));\n"
        "    float4 x2 = ucl::Convert<float4>(args.x.Read(t, B, s_base + "
        "2));\n"
        "    float4 x3 = ucl::Convert<float4>(args.x.Read(t, B, s_base + "
        "3));\n"
        "    float4 x4 = ucl::Convert<float4>(args.x.Read(t, B, s_base + "
        "4));\n"
        "    float4 x5 = ucl::Convert<float4>(args.x.Read(t, B, s_base + "
        "5));\n"
        "    float4 x6 = ucl::Convert<float4>(args.x.Read(t, B, s_base + "
        "6));\n"
        "    float4 x7 = ucl::Convert<float4>(args.x.Read(t, B, s_base + "
        "7));\n");
    if (has_gate_zp || has_up_zp ||
        (gpu_info.IsApiOpenCl() && use_opencl_bitmask)) {
      absl::StrAppend(
          &up_code,
          "    float4 x_s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + "
          "x7));\n"
          "    float x_sum = (x_s4.x + x_s4.y) + (x_s4.z + x_s4.w);\n");
    }
    if (fp_int4_unpack) {
      AppendDeinterleaveX0To7(&up_code, "    ");
    }
    const int gate_s_div = std::max(1, gate_exps.scale_blocks_per_group);
    const int up_s_div = std::max(1, up_exps.scale_blocks_per_group);
    AppendInt4Block32Up4Rows(&up_code, gpu_info, gate_s_div, up_s_div,
                             has_gate_zp, has_up_zp, use_opencl_bitmask);
    absl::StrAppend(&up_code, "  }\n");
  } else if (gate_exps.mode == MoeWeightMode::kInt8Block32) {
    const int blocks_per_row = hidden_size / 32;
    up_op->args_.AddInt("blocks_per_row", blocks_per_row);
    absl::StrAppend(
        &up_code,
        "  for (int b = lane; b < args.blocks_per_row; b += 16) {\n"
        "    int s_base = b * 8;\n"
        "    float4 x0 = ucl::Convert<float4>(args.x.Read(t, B, s_base + "
        "0));\n"
        "    float4 x1 = ucl::Convert<float4>(args.x.Read(t, B, s_base + "
        "1));\n"
        "    float4 x2 = ucl::Convert<float4>(args.x.Read(t, B, s_base + "
        "2));\n"
        "    float4 x3 = ucl::Convert<float4>(args.x.Read(t, B, s_base + "
        "3));\n"
        "    float4 x4 = ucl::Convert<float4>(args.x.Read(t, B, s_base + "
        "4));\n"
        "    float4 x5 = ucl::Convert<float4>(args.x.Read(t, B, s_base + "
        "5));\n"
        "    float4 x6 = ucl::Convert<float4>(args.x.Read(t, B, s_base + "
        "6));\n"
        "    float4 x7 = ucl::Convert<float4>(args.x.Read(t, B, s_base + "
        "7));\n");
    if (has_gate_zp || has_up_zp) {
      absl::StrAppend(
          &up_code,
          "    float4 x_s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + "
          "x7));\n"
          "    float x_sum = (x_s4.x + x_s4.y) + (x_s4.z + x_s4.w);\n");
    }
    for (int m = 0; m < 4; ++m) {
      const std::string g_acc = absl::StrCat("g", m);
      const std::string u_acc = absl::StrCat("u", m);
      absl::StrAppend(&up_code, "    {\n", "      int blk_idx = (r0 + ", m,
                      ") * args.blocks_per_row + b;\n",
                      "      int sc = blk_idx % 4;\n");
      AppendReadPaddedFloatScalar(&up_code, "      ", "gs", "gate_s", "blk_idx",
                                  "sc");
      AppendReadPaddedFloatScalar(&up_code, "      ", "us", "up_s", "blk_idx",
                                  "sc");
      if (has_gate_zp) {
        AppendReadPaddedFloatScalar(&up_code, "      ", "gzp", "gate_zp",
                                    "blk_idx", "sc");
      }
      if (has_up_zp) {
        AppendReadPaddedFloatScalar(&up_code, "      ", "uzp", "up_zp",
                                    "blk_idx", "sc");
      }
      absl::StrAppend(&up_code,
                      "      int4 gq0 = args.gate_w.Read(blk_idx * 2 + 0);\n"
                      "      int4 gq1 = args.gate_w.Read(blk_idx * 2 + 1);\n"
                      "      int4 uq0 = args.up_w.Read(blk_idx * 2 + 0);\n"
                      "      int4 uq1 = args.up_w.Read(blk_idx * 2 + 1);\n");
      AppendInt8Block32DequantDot(&up_code, "      ", g_acc, "gq0", "gq1", "gs",
                                  has_gate_zp ? "gzp" : "");
      AppendInt8Block32DequantDot(&up_code, "      ", u_acc, "uq0", "uq1", "us",
                                  has_up_zp ? "uzp" : "");
      absl::StrAppend(&up_code, "    }\n");
    }
    absl::StrAppend(&up_code, "  }\n");
  } else if (gate_exps.mode == MoeWeightMode::kInt8PerChannel) {
    const int packs_per_row = hidden_size / 16;
    up_op->args_.AddInt("packs_per_row", packs_per_row);
    absl::StrAppend(&up_code,
                    "  for (int p = lane; p < args.packs_per_row; p += 16) {\n"
                    "    int s_base = p * 4;\n"
                    "    float4 x0 = ucl::Convert<float4>(args.x.Read(t, B, "
                    "s_base + 0));\n"
                    "    float4 x1 = ucl::Convert<float4>(args.x.Read(t, B, "
                    "s_base + 1));\n"
                    "    float4 x2 = ucl::Convert<float4>(args.x.Read(t, B, "
                    "s_base + 2));\n"
                    "    float4 x3 = ucl::Convert<float4>(args.x.Read(t, B, "
                    "s_base + 3));\n");
    for (int m = 0; m < 4; ++m) {
      const std::string g_acc = absl::StrCat("g", m);
      const std::string u_acc = absl::StrCat("u", m);
      absl::StrAppend(&up_code, "    {\n", "      int p_idx = (r0 + ", m,
                      ") * args.packs_per_row + p;\n",
                      "      int4 gq = args.gate_w.Read(p_idx);\n",
                      "      int4 uq = args.up_w.Read(p_idx);\n");
      AppendInt8Pack16Dot(&up_code, "      ", g_acc, "gq", /*x_base=*/0);
      AppendInt8Pack16Dot(&up_code, "      ", u_acc, "uq", /*x_base=*/0);
      absl::StrAppend(&up_code, "    }\n");
    }
    absl::StrAppend(
        &up_code,
        "  }\n"
        "  float4 gs_vec = ucl::Convert<float4>(args.gate_s.Read(r0 / 4));\n"
        "  float4 us_vec = ucl::Convert<float4>(args.up_s.Read(r0 / 4));\n"
        "  g0 *= gs_vec.x; g1 *= gs_vec.y; g2 *= gs_vec.z; g3 *= gs_vec.w;\n"
        "  u0 *= us_vec.x; u1 *= us_vec.y; u2 *= us_vec.z; u3 *= "
        "us_vec.w;\n");
  } else {
    absl::StrAppend(
        &up_code,
        "  for (int s = lane; s < args.d_slices; s += 16) {\n"
        "    float4 xv = ucl::Convert<float4>(args.x.Read(t, B, s));\n"
        "    g0 += dot(xv, ucl::Convert<float4>(args.gate_w.Read((r0 + 0) * "
        "args.d_slices + s)));\n"
        "    g1 += dot(xv, ucl::Convert<float4>(args.gate_w.Read((r0 + 1) * "
        "args.d_slices + s)));\n"
        "    g2 += dot(xv, ucl::Convert<float4>(args.gate_w.Read((r0 + 2) * "
        "args.d_slices + s)));\n"
        "    g3 += dot(xv, ucl::Convert<float4>(args.gate_w.Read((r0 + 3) * "
        "args.d_slices + s)));\n"
        "    u0 += dot(xv, ucl::Convert<float4>(args.up_w.Read((r0 + 0) * "
        "args.d_slices + s)));\n"
        "    u1 += dot(xv, ucl::Convert<float4>(args.up_w.Read((r0 + 1) * "
        "args.d_slices + s)));\n"
        "    u2 += dot(xv, ucl::Convert<float4>(args.up_w.Read((r0 + 2) * "
        "args.d_slices + s)));\n"
        "    u3 += dot(xv, ucl::Convert<float4>(args.up_w.Read((r0 + 3) * "
        "args.d_slices + s)));\n"
        "  }\n");
  }

  if (wave_up) {
    absl::StrAppend(&up_code,
                    "  float4 gv = ucl::Init<float4>(g0, g1, g2, g3);\n"
                    "  float4 uv = ucl::Init<float4>(u0, u1, u2, u3);\n"
                    "  gv += ucl::WaveShuffleXor(gv, 8u);\n"
                    "  uv += ucl::WaveShuffleXor(uv, 8u);\n"
                    "  gv += ucl::WaveShuffleXor(gv, 4u);\n"
                    "  uv += ucl::WaveShuffleXor(uv, 4u);\n"
                    "  gv += ucl::WaveShuffleXor(gv, 2u);\n"
                    "  uv += ucl::WaveShuffleXor(uv, 2u);\n"
                    "  gv += ucl::WaveShuffleXor(gv, 1u);\n"
                    "  uv += ucl::WaveShuffleXor(uv, 1u);\n"
                    "  if (lane == 0 && s_out < args.inter_slices) {\n");
  } else {
    absl::StrAppend(&up_code,
                    "  g_red[tid] = ucl::Init<float4>(g0, g1, g2, g3);\n"
                    "  u_red[tid] = ucl::Init<float4>(u0, u1, u2, u3);\n"
                    "  ucl::SyncThreads<WorkGroup, Local>();\n"
                    "  for (int stride = 8; stride > 0; stride >>= 1) {\n"
                    "    if (lane < stride) {\n"
                    "      g_red[tid] += g_red[tid + stride];\n"
                    "      u_red[tid] += u_red[tid + stride];\n"
                    "    }\n"
                    "    ucl::SyncThreads<WorkGroup, Local>();\n"
                    "  }\n"
                    "  if (lane == 0 && s_out < args.inter_slices) {\n"
                    "    float4 gv = g_red[tid];\n"
                    "    float4 uv = u_red[tid];\n");
  }
  absl::StrAppend(&up_code, EmitGatedActivation(data.use_gelu, "    "));
  absl::StrAppend(
      &up_code,
      "    float4 res = act * uv;\n"
      "    { args.out::type lrt_wv = ucl::Convert<args.out::type>(res); "
      "args.out.Write(lrt_wv, t, k_slot, s_out); }\n"
      "  }\n"
      "}\n");
  if (wave_up) ResolveWaveSimd(gpu_info, &up_code);
  up_op->code_ = std::move(up_code);
  ctx.gpu_model_builder->AddGpuOperation(up_srcs, up_dsts, std::move(up_op),
                                         "moe_up_swiglu");
}

// --------------------------------------------------------------------------
// Kernel 3: Selected-Expert Down Projection + Weighted Accumulation
//   8 threads per output slice (4 output rows), 4 output slices per 32-thread
//   group, and 8 groups per 256-thread workgroup splitting the `top_k` slots.
// --------------------------------------------------------------------------
void AddDecodeMoeDownOp(SparseMoeLowering& m) {
  // Keep `seq_len >= 2` aligned with `AddDecodeMoeDownDedupOp`'s signed-nibble
  // unpack so `batch > 1` fallback matches `batch == 1` dedup within 1e-4.
  const bool use_opencl_bitmask =
      m.seq_len == 1 &&
      UseDecodeMoeEnvDefaultTrue("LRT_MOE_INT4_BITMASK_UNPACK");
  if (UseDecodeMoeEnvDefaultTrue("LRT_MOE_DECODE_DOWN_2SLICE") &&
      m.down_exps.mode == MoeWeightMode::kInt4Block32 && m.d_slices >= 32) {
    AddFused2SliceDecodeMoeDownInt4Op(m, use_opencl_bitmask);
    return;
  }
  MlDriftBuildContext& ctx = m.ctx;
  const ml_drift::GpuInfo& gpu_info = m.gpu_info;
  const int batch = m.batch;
  const int seq_len = m.seq_len;
  const int hidden_size = m.hidden_size;
  const int moe_inter = m.moe_inter;
  const int top_k = m.top_k;
  const int d_slices = m.d_slices;
  const int inter_slices = m.inter_slices;
  const MlDriftTensorHandle& out = m.out;
  const MlDriftTensorHandle& sel_idx = m.sel_idx;
  const MlDriftTensorHandle& sel_w = m.sel_w;
  const MlDriftTensorHandle& exp_hidden = m.exp_hidden;
  const MoeConstantWeightHandles& down_exps = m.down_exps;
  const int down_groups_x = (d_slices + 3) / 4;
  auto down_op = std::make_unique<FixedWorkgroupOp>(
      ml_drift::int3(down_groups_x * 256, seq_len * batch, 1),
      ml_drift::int3(256, 1, 1));
  down_op->AddSrcTensor("hidden", exp_hidden.tensor_desc);
  down_op->AddSrcTensor("sel_idx", sel_idx.tensor_desc);
  down_op->AddSrcTensor("sel_w", sel_w.tensor_desc);
  down_op->AddSrcTensor("down_w", down_exps.weight_handle.tensor_desc);
  std::vector<MlDriftTensorHandle> down_srcs = {exp_hidden, sel_idx, sel_w,
                                                down_exps.weight_handle};
  const bool has_down_zp = down_exps.zero_point_handle.has_value();
  if (down_exps.scale_handle.has_value()) {
    down_op->AddSrcTensor("down_s", down_exps.scale_handle->tensor_desc);
    down_srcs.push_back(*down_exps.scale_handle);
  }
  if (has_down_zp) {
    down_op->AddSrcTensor("down_zp", down_exps.zero_point_handle->tensor_desc);
    down_srcs.push_back(*down_exps.zero_point_handle);
  }
  down_op->AddDstTensor("out", out.tensor_desc);
  down_op->args_.AddInt("d_slices", d_slices);
  down_op->args_.AddInt("inter_slices", inter_slices);
  down_op->args_.AddInt("hidden_size", hidden_size);
  down_op->args_.AddInt("top_k", top_k);

  const bool wave_down = SupportsExactWave32Shuffle(gpu_info);
  const bool fp_int4_unpack = gpu_info.IsApiMetal() || gpu_info.IsApiOpenCl();
  std::string down_code;
  if (wave_down) {
    down_code = "#pragma OPENCL EXTENSION ucl_wave_simd: enable\n";
  }
  if (gpu_info.IsApiOpenCl()) {
    absl::StrAppend(&down_code,
                    "__attribute__((reqd_work_group_size(256, 1, 1)))\n");
  }
  absl::StrAppend(
      &down_code,
      "MAIN_FUNCTION($0) {\n"
      "  int tid = ucl::GetLocalId<0>();\n"
      "  int kg = tid / 32;\n"
      "  int t32 = tid % 32;\n"
      "  int sub_row = t32 / 8;\n"
      "  int lane = t32 % 8;\n"
      "  int s_d = ucl::GetGroupId<0>() * 4 + sub_row;\n"
      "  int linear_tb = ucl::GetGroupId<1>();\n"
      "  int t = linear_tb / args.hidden.Batch();\n"
      "  int B = linear_tb % args.hidden.Batch();\n"
      "  args.hidden.SetBatchRef(B);\n"
      "  args.sel_idx.SetBatchRef(B);\n"
      "  args.sel_w.SetBatchRef(B);\n"
      "  __local float4 acc_red[",
      wave_down ? 32 : 256,
      "];\n"
      "  float4 total_acc = ucl::Init<float4>(0.0f);\n"
      "  int d_clamped = min(s_d, args.d_slices - 1) * 4;\n"
      "  for (int k_slot = kg; k_slot < args.top_k; k_slot += 8) {\n"
      "    int4 idx_vec = args.sel_idx.Read(t, 0, k_slot / 4);\n"
      "    float4 w_vec = "
      "ucl::Convert<float4>(args.sel_w.Read(t, 0, k_slot / 4));\n"
      "    int kc = k_slot % 4;\n"
      "    int exp_id = idx_vec.w;\n"
      "    float wk = w_vec.w;\n"
      "    if (kc == 0) {\n"
      "      exp_id = idx_vec.x;\n"
      "      wk = w_vec.x;\n"
      "    } else if (kc == 1) {\n"
      "      exp_id = idx_vec.y;\n"
      "      wk = w_vec.y;\n"
      "    } else if (kc == 2) {\n"
      "      exp_id = idx_vec.z;\n"
      "      wk = w_vec.z;\n"
      "    }\n"
      "    int r0 = exp_id * args.hidden_size + d_clamped;\n"
      "    float d0 = 0.0f; float d1 = 0.0f; float d2 = 0.0f; "
      "float d3 = 0.0f;\n");

  if (down_exps.mode == MoeWeightMode::kInt4Block32) {
    const int blocks_per_row = moe_inter / 32;
    down_op->args_.AddInt("blocks_per_row", blocks_per_row);
    absl::StrAppend(
        &down_code,
        "    for (int b = lane; b < args.blocks_per_row; b += 8) {\n"
        "      int s_base = b * 8;\n"
        "      float4 x0 = ucl::Convert<float4>(args.hidden.Read(t, k_slot, "
        "s_base + 0));\n"
        "      float4 x1 = ucl::Convert<float4>(args.hidden.Read(t, k_slot, "
        "s_base + 1));\n"
        "      float4 x2 = ucl::Convert<float4>(args.hidden.Read(t, k_slot, "
        "s_base + 2));\n"
        "      float4 x3 = ucl::Convert<float4>(args.hidden.Read(t, k_slot, "
        "s_base + 3));\n"
        "      float4 x4 = ucl::Convert<float4>(args.hidden.Read(t, k_slot, "
        "s_base + 4));\n"
        "      float4 x5 = ucl::Convert<float4>(args.hidden.Read(t, k_slot, "
        "s_base + 5));\n"
        "      float4 x6 = ucl::Convert<float4>(args.hidden.Read(t, k_slot, "
        "s_base + 6));\n"
        "      float4 x7 = ucl::Convert<float4>(args.hidden.Read(t, k_slot, "
        "s_base + 7));\n");
    if (has_down_zp || (gpu_info.IsApiOpenCl() && use_opencl_bitmask)) {
      absl::StrAppend(
          &down_code,
          "      float4 x_s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + "
          "x7));\n"
          "      float x_sum = (x_s4.x + x_s4.y) + (x_s4.z + x_s4.w);\n");
    }
    if (fp_int4_unpack) {
      AppendDeinterleaveX0To7(&down_code, "      ");
    }
    const int down_s_div = std::max(1, down_exps.scale_blocks_per_group);
    for (int m = 0; m < 4; ++m) {
      const std::string d_acc = absl::StrCat("d", m);
      absl::StrAppend(&down_code, "      {\n", "        int blk_idx = (r0 + ",
                      m, ") * args.blocks_per_row + b;\n");
      if (down_s_div == 1) {
        absl::StrAppend(&down_code, "        int sc = blk_idx % 4;\n");
        AppendReadPaddedFloatScalar(&down_code, "        ", "ds", "down_s",
                                    "blk_idx", "sc");
        if (has_down_zp) {
          AppendReadPaddedFloatScalar(&down_code, "        ", "dzp", "down_zp",
                                      "blk_idx", "sc");
        }
      } else {
        const std::string d_expr = ScaleBlockIndexExpr("blk_idx", down_s_div);
        absl::StrAppend(&down_code, "        int d_sidx = ", d_expr,
                        ";\n        int d_sc = d_sidx & 3;\n");
        AppendReadPaddedFloatScalar(&down_code, "        ", "ds", "down_s",
                                    "d_sidx", "d_sc");
        if (has_down_zp) {
          AppendReadPaddedFloatScalar(&down_code, "        ", "dzp", "down_zp",
                                      "d_sidx", "d_sc");
        }
      }
      absl::StrAppend(&down_code,
                      "        int4 dq = args.down_w.Read(blk_idx);\n");
      AppendInt4Block32DequantDot(&down_code, "        ", d_acc, "dq", "ds",
                                  has_down_zp ? "dzp" : "", &gpu_info,
                                  use_opencl_bitmask);
      absl::StrAppend(&down_code, "      }\n");
    }
    absl::StrAppend(&down_code, "    }\n");
  } else if (down_exps.mode == MoeWeightMode::kInt8Block32) {
    const int blocks_per_row = moe_inter / 32;
    down_op->args_.AddInt("blocks_per_row", blocks_per_row);
    absl::StrAppend(
        &down_code,
        "    for (int b = lane; b < args.blocks_per_row; b += 8) {\n"
        "      int s_base = b * 8;\n"
        "      float4 x0 = ucl::Convert<float4>(args.hidden.Read(t, k_slot, "
        "s_base + 0));\n"
        "      float4 x1 = ucl::Convert<float4>(args.hidden.Read(t, k_slot, "
        "s_base + 1));\n"
        "      float4 x2 = ucl::Convert<float4>(args.hidden.Read(t, k_slot, "
        "s_base + 2));\n"
        "      float4 x3 = ucl::Convert<float4>(args.hidden.Read(t, k_slot, "
        "s_base + 3));\n"
        "      float4 x4 = ucl::Convert<float4>(args.hidden.Read(t, k_slot, "
        "s_base + 4));\n"
        "      float4 x5 = ucl::Convert<float4>(args.hidden.Read(t, k_slot, "
        "s_base + 5));\n"
        "      float4 x6 = ucl::Convert<float4>(args.hidden.Read(t, k_slot, "
        "s_base + 6));\n"
        "      float4 x7 = ucl::Convert<float4>(args.hidden.Read(t, k_slot, "
        "s_base + 7));\n");
    if (has_down_zp) {
      absl::StrAppend(
          &down_code,
          "      float4 x_s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + "
          "x7));\n"
          "      float x_sum = (x_s4.x + x_s4.y) + (x_s4.z + x_s4.w);\n");
    }
    for (int m = 0; m < 4; ++m) {
      const std::string d_acc = absl::StrCat("d", m);
      absl::StrAppend(&down_code, "      {\n", "        int blk_idx = (r0 + ",
                      m, ") * args.blocks_per_row + b;\n",
                      "        int sc = blk_idx % 4;\n");
      AppendReadPaddedFloatScalar(&down_code, "        ", "ds", "down_s",
                                  "blk_idx", "sc");
      if (has_down_zp) {
        AppendReadPaddedFloatScalar(&down_code, "        ", "dzp", "down_zp",
                                    "blk_idx", "sc");
      }
      absl::StrAppend(
          &down_code,
          "        int4 dq0 = args.down_w.Read(blk_idx * 2 + 0);\n"
          "        int4 dq1 = args.down_w.Read(blk_idx * 2 + 1);\n");
      AppendInt8Block32DequantDot(&down_code, "        ", d_acc, "dq0", "dq1",
                                  "ds", has_down_zp ? "dzp" : "");
      absl::StrAppend(&down_code, "      }\n");
    }
    absl::StrAppend(&down_code, "    }\n");
  } else if (down_exps.mode == MoeWeightMode::kInt8PerChannel) {
    const int packs_per_row = moe_inter / 16;
    down_op->args_.AddInt("packs_per_row", packs_per_row);
    absl::StrAppend(
        &down_code,
        "    for (int p = lane; p < args.packs_per_row; p += 8) {\n"
        "      int s_base = p * 4;\n"
        "      float4 x0 = ucl::Convert<float4>(args.hidden.Read(t, k_slot, "
        "s_base + 0));\n"
        "      float4 x1 = ucl::Convert<float4>(args.hidden.Read(t, k_slot, "
        "s_base + 1));\n"
        "      float4 x2 = ucl::Convert<float4>(args.hidden.Read(t, k_slot, "
        "s_base + 2));\n"
        "      float4 x3 = ucl::Convert<float4>(args.hidden.Read(t, k_slot, "
        "s_base + 3));\n");
    for (int m = 0; m < 4; ++m) {
      const std::string d_acc = absl::StrCat("d", m);
      absl::StrAppend(&down_code, "      {\n", "        int p_idx = (r0 + ", m,
                      ") * args.packs_per_row + p;\n",
                      "        int4 dq = args.down_w.Read(p_idx);\n");
      AppendInt8Pack16Dot(&down_code, "        ", d_acc, "dq", /*x_base=*/0);
      absl::StrAppend(&down_code, "      }\n");
    }
    absl::StrAppend(&down_code,
                    "    }\n"
                    "    float4 ds_vec = "
                    "ucl::Convert<float4>(args.down_s.Read(r0 / 4));\n"
                    "    d0 *= ds_vec.x; d1 *= ds_vec.y; d2 *= ds_vec.z; d3 "
                    "*= ds_vec.w;\n");
  } else {
    absl::StrAppend(
        &down_code,
        "    for (int s = lane; s < args.inter_slices; s += 8) {\n"
        "      float4 xv = ucl::Convert<float4>(args.hidden.Read(t, k_slot, "
        "s));\n"
        "      d0 += dot(xv, ucl::Convert<float4>(args.down_w.Read((r0 + 0) "
        "* args.inter_slices + s)));\n"
        "      d1 += dot(xv, ucl::Convert<float4>(args.down_w.Read((r0 + 1) "
        "* args.inter_slices + s)));\n"
        "      d2 += dot(xv, ucl::Convert<float4>(args.down_w.Read((r0 + 2) "
        "* args.inter_slices + s)));\n"
        "      d3 += dot(xv, ucl::Convert<float4>(args.down_w.Read((r0 + 3) "
        "* args.inter_slices + s)));\n"
        "    }\n");
  }

  if (wave_down) {
    absl::StrAppend(
        &down_code,
        "    total_acc += wk * ucl::Init<float4>(d0, d1, d2, d3);\n"
        "  }\n"
        "  total_acc += ucl::WaveShuffleXor(total_acc, 4u);\n"
        "  total_acc += ucl::WaveShuffleXor(total_acc, 2u);\n"
        "  total_acc += ucl::WaveShuffleXor(total_acc, 1u);\n"
        "  if (lane == 0) {\n"
        "    acc_red[kg * 4 + sub_row] = total_acc;\n"
        "  }\n"
        "  ucl::SyncThreads<WorkGroup, Local>();\n"
        "  if (kg == 0 && lane == 0 && s_d < args.d_slices) {\n"
        "    float4 res = acc_red[sub_row];\n"
        "    for (int g = 1; g < 8; ++g) {\n"
        "      res += acc_red[g * 4 + sub_row];\n"
        "    }\n"
        "    { args.out::type lrt_wv = ucl::Convert<args.out::type>(res); "
        "args.out.Write(lrt_wv, t, B, s_d); }\n"
        "  }\n"
        "}\n");
    ResolveWaveSimd(gpu_info, &down_code);
  } else {
    absl::StrAppend(
        &down_code,
        "    total_acc += wk * ucl::Init<float4>(d0, d1, d2, d3);\n"
        "  }\n"
        "  acc_red[tid] = total_acc;\n"
        "  ucl::SyncThreads<WorkGroup, Local>();\n"
        "  for (int stride = 4; stride > 0; stride >>= 1) {\n"
        "    if (lane < stride) {\n"
        "      acc_red[tid] += acc_red[tid + stride];\n"
        "    }\n"
        "    ucl::SyncThreads<WorkGroup, Local>();\n"
        "  }\n"
        "  if (kg == 0 && lane == 0 && s_d < args.d_slices) {\n"
        "    float4 res = acc_red[tid];\n"
        "    for (int g = 1; g < 8; ++g) {\n"
        "      res += acc_red[g * 32 + tid];\n"
        "    }\n"
        "    { args.out::type lrt_wv = ucl::Convert<args.out::type>(res); "
        "args.out.Write(lrt_wv, t, B, s_d); }\n"
        "  }\n"
        "}\n");
  }
  down_op->code_ = std::move(down_code);
  ctx.gpu_model_builder->AddGpuOperation(down_srcs, {out}, std::move(down_op),
                                         "moe_down_accum");
}

// --------------------------------------------------------------------------
// Small-Batch Speculative Verify Expert Deduplication (`2 <= seq_len <= 8`,
// `seq_len * top_k <= 64`):
//   1. `moe_dedup_small_batch`: 1 workgroup (32 threads) buckets the `<= 64`
//      `(token, k_slot)` pairs by `exp_id` into compact unique-expert entries
//      (`uniq_exp`, `uniq_pairs`) so each shared expert is read and dequantized
//      once across all verify tokens that route to it.
//   2. `moe_up_swiglu_dedup`: 4 rows/thread x 16 lanes/slice, 4 slices per
//      64-thread WG (exact 128B cache-line coalescing; zero local memory /
//      zero barriers on Wave32 Metal/WebGPU).
//   3. `moe_down_dedup`: 4 rows/thread x 8 lanes/slice, 8 slices per 64-thread
//      WG writing per-pair outputs `[1, top_k, seq_len, hidden_size]`, followed
//      by `AddMoeCombineOp` (linkable with residual `Add`).
// --------------------------------------------------------------------------
bool MoeDedupSmallBatchEnabled() {
  const char* env = std::getenv("LRT_MOE_DEDUP_SMALL_BATCH");
  if (env == nullptr || *env == '\0') return true;
  const absl::string_view sv(env);
  return sv != "0" && sv != "false";
}

// Unpacks one 32-bit `int` word (`q_expr`) containing 8 signed INT4 nibbles
// into two `float4` vectors `<wa_var>` and `<wb_var>`. On Metal/OpenCL
// FP-pipe unpack (`fp_unpack == true`), `<wa_var>` holds even indices
// `{0,2,4,6}` and `<wb_var>` holds odd indices `{1,3,5,7}`; on bitshift
// unpack (`fp_unpack == false`), `<wa_var>` holds `{0,1,2,3}` and `<wb_var>`
// holds `{4,5,6,7}`.
void AppendInt4WordUnpack(std::string* code, absl::string_view indent,
                          absl::string_view q_expr, absl::string_view wa_var,
                          absl::string_view wb_var,
                          const ml_drift::GpuInfo& gpu_info) {
  if (gpu_info.IsApiMetal()) {
    absl::StrAppend(
        code, indent, "half4 ", wa_var, "_bh = ucl::Convert<half4>(",
        "ucl::Reinterpret<uint, uchar4>(ucl::Reinterpret<int, uint>(", q_expr,
        ") ^ 0x88888888u));\n", indent, "half4 ", wb_var, "_hi = floor(",
        wa_var, "_bh * 0.0625h);\n", indent, "half4 ", wa_var, "_lo = fma(",
        wb_var, "_hi, half4(-16.0h), ", wa_var, "_bh - half4(8.0h));\n", indent,
        wb_var, "_hi -= half4(8.0h);\n", indent, "float4 ", wa_var,
        " = ucl::Convert<float4>(", wa_var, "_lo);\n", indent, "float4 ",
        wb_var, " = ucl::Convert<float4>(", wb_var, "_hi);\n");
  } else if (gpu_info.IsApiOpenCl()) {
    absl::StrAppend(
        code, indent, "float4 ", wa_var, "_bh = ucl::Convert<float4>(",
        "ucl::Reinterpret<uint, uchar4>(ucl::Reinterpret<int, uint>(", q_expr,
        ") ^ 0x88888888u));\n", indent, "float4 ", wb_var, " = floor(", wa_var,
        "_bh * 0.0625f);\n", indent, "float4 ", wa_var, " = fma(", wb_var,
        ", ucl::Init<float4>(-16.0f), ", wa_var,
        "_bh - ucl::Init<float4>(8.0f));\n", indent, wb_var,
        " -= ucl::Init<float4>(8.0f);\n");
  } else {
    absl::StrAppend(code, indent, "float4 ", wa_var,
                    " = ucl::Convert<float4>(ucl::Init<int4>((", q_expr,
                    " << 28u) >> 28u, (", q_expr, " << 24u) >> 28u, (", q_expr,
                    " << 20u) >> 28u, (", q_expr, " << 16u) >> 28u));\n",
                    indent, "float4 ", wb_var,
                    " = ucl::Convert<float4>(ucl::Init<int4>((", q_expr,
                    " << 12u) >> 28u, (", q_expr, " << 8u) >> 28u, (", q_expr,
                    " << 4u) >> 28u, ", q_expr, " >> 28u));\n");
  }
}

void AddMoeDedupSmallBatchOp(const SparseMoeLowering& m,
                             const MlDriftTensorHandle& uniq_exp,
                             const MlDriftTensorHandle& uniq_pairs) {
  MlDriftBuildContext& ctx = m.ctx;
  const ml_drift::GpuInfo& gpu_info = m.gpu_info;
  const int num_pairs = m.seq_len * m.top_k;
  const bool has_hi = m.seq_len > 4;
  auto op = std::make_unique<FixedWorkgroupOp>(ml_drift::int3(32, 1, 1),
                                               ml_drift::int3(32, 1, 1));
  op->AddSrcTensor("sel_idx", m.sel_idx.tensor_desc);
  op->AddDstTensor("uniq_exp", uniq_exp.tensor_desc);
  op->AddDstTensor("uniq_pairs", uniq_pairs.tensor_desc);
  op->args_.AddInt("num_pairs", num_pairs);
  op->args_.AddInt("top_k", m.top_k);
  op->args_.AddInt("num_experts", m.num_experts);
  std::string code = absl::StrCat(
      ReqdWorkGroupSize1D(gpu_info, 32),
      "MAIN_FUNCTION($0) {\n"
      "  int tid = ucl::GetLocalId<0>();\n"
      "  args.sel_idx.SetBatchRef(0);\n"
      "  __local int pair_exp[64];\n"
      "  __local int exp_slot[256];\n"
      "  __local int u_exp[64];\n"
      "  __local int u_cnt[64];\n"
      "  __local int u_pk[512];\n"
      "  for (int e = tid; e < args.num_experts; e += 32) {\n"
      "    exp_slot[e] = -1;\n"
      "  }\n"
      "  for (int p = tid; p < args.num_pairs; p += 32) {\n"
      "    int t = p / args.top_k;\n"
      "    int k = p % args.top_k;\n"
      "    int4 iv = args.sel_idx.Read(t, 0, k / 4);\n"
      "    int kc = k % 4;\n"
      "    int eid = iv.w;\n"
      "    if (kc == 0) {\n"
      "      eid = iv.x;\n"
      "    } else if (kc == 1) {\n"
      "      eid = iv.y;\n"
      "    } else if (kc == 2) {\n"
      "      eid = iv.z;\n"
      "    }\n"
      "    eid = min(max(eid, 0), args.num_experts - 1);\n"
      "    pair_exp[p] = eid;\n"
      "    u_exp[p] = 0;\n"
      "    u_cnt[p] = 0;\n"
      "  }\n"
      "  for (int i = tid; i < args.num_pairs * 8; i += 32) {\n"
      "    u_pk[i] = 0;\n"
      "  }\n"
      "  ucl::SyncThreads<WorkGroup, Local>();\n"
      "  if (tid == 0) {\n"
      "    int n_uniq = 0;\n"
      "    for (int p = 0; p < args.num_pairs; ++p) {\n"
      "      int eid = pair_exp[p];\n"
      "      int u = exp_slot[eid];\n"
      "      if (u < 0 || u_cnt[u] >= ",
      m.seq_len,
      ") {\n"
      "        u = n_uniq;\n"
      "        n_uniq += 1;\n"
      "        exp_slot[eid] = u;\n"
      "        u_exp[u] = eid;\n"
      "        u_cnt[u] = 0;\n"
      "      }\n"
      "      int t = p / args.top_k;\n"
      "      int k = p % args.top_k;\n"
      "      int c = u_cnt[u];\n"
      "      u_pk[u * 8 + c] = (t << 8) | k;\n"
      "      u_cnt[u] = c + 1;\n"
      "    }\n"
      "  }\n"
      "  ucl::SyncThreads<WorkGroup, Local>();\n"
      "  for (int u = tid; u < args.num_pairs; u += 32) {\n"
      "    int4 meta = ucl::Init<int4>(u_exp[u], u_cnt[u], 0, 0);\n"
      "    { args.uniq_exp::type lrt_wv = "
      "ucl::Convert<args.uniq_exp::type>(meta); "
      "args.uniq_exp.Write(lrt_wv, u, 0, 0); }\n"
      "    int base = u * 8;\n"
      "    int4 p0 = ucl::Init<int4>(u_pk[base + 0], u_pk[base + 1], "
      "u_pk[base + 2], u_pk[base + 3]);\n"
      "    { args.uniq_pairs::type lrt_p0 = "
      "ucl::Convert<args.uniq_pairs::type>(p0); "
      "args.uniq_pairs.Write(lrt_p0, 0, u, 0); }\n");
  if (has_hi) {
    absl::StrAppend(
        &code,
        "    int4 p1 = ucl::Init<int4>(u_pk[base + 4], u_pk[base + 5], "
        "u_pk[base + 6], u_pk[base + 7]);\n"
        "    { args.uniq_pairs::type lrt_p1 = "
        "ucl::Convert<args.uniq_pairs::type>(p1); "
        "args.uniq_pairs.Write(lrt_p1, 1, u, 0); }\n");
  }
  absl::StrAppend(&code, "  }\n}\n");
  op->code_ = std::move(code);
  ctx.gpu_model_builder->AddGpuOperation({m.sel_idx}, {uniq_exp, uniq_pairs},
                                         std::move(op),
                                         "moe_dedup_small_batch");
}

void AppendUnpackPairIds(std::string* code, int seq_len) {
  absl::StrAppend(code,
                  "  int4 pk0 = args.uniq_pairs.Read(0, u, 0);\n"
                  "  int t_0 = pk0.x >> 8; int k_0 = pk0.x & 255;\n"
                  "  int t_1 = pk0.y >> 8; int k_1 = pk0.y & 255;\n");
  if (seq_len > 2) {
    absl::StrAppend(code, "  int t_2 = pk0.z >> 8; int k_2 = pk0.z & 255;\n");
  }
  if (seq_len > 3) {
    absl::StrAppend(code, "  int t_3 = pk0.w >> 8; int k_3 = pk0.w & 255;\n");
  }
  if (seq_len > 4) {
    absl::StrAppend(code,
                    "  int4 pk1 = args.uniq_pairs.Read(1, u, 0);\n"
                    "  int t_4 = pk1.x >> 8; int k_4 = pk1.x & 255;\n");
  }
  if (seq_len > 5) {
    absl::StrAppend(code, "  int t_5 = pk1.y >> 8; int k_5 = pk1.y & 255;\n");
  }
  if (seq_len > 6) {
    absl::StrAppend(code, "  int t_6 = pk1.z >> 8; int k_6 = pk1.z & 255;\n");
  }
  if (seq_len > 7) {
    absl::StrAppend(code, "  int t_7 = pk1.w >> 8; int k_7 = pk1.w & 255;\n");
  }
}

void AppendDedupUpReduceAndWrite(std::string* code, absl::string_view indent,
                                 bool wave_up, bool use_gelu, int max_c,
                                 int unguarded_prefix) {
  if (wave_up) {
    for (int c = 0; c < max_c; ++c) {
      const bool guarded = c >= unguarded_prefix;
      if (guarded) absl::StrAppend(code, indent, "if (", c, " < cnt) {\n");
      const std::string ind =
          guarded ? absl::StrCat(indent, "  ") : std::string(indent);
      absl::StrAppend(
          code, ind, "{\n", ind, "  float4 gv = g_", c, "; float4 uv = u_", c,
          ";\n", ind, "  gv += ucl::WaveShuffleXor(gv, 8u);\n", ind,
          "  uv += ucl::WaveShuffleXor(uv, 8u);\n", ind,
          "  gv += ucl::WaveShuffleXor(gv, 4u);\n", ind,
          "  uv += ucl::WaveShuffleXor(uv, 4u);\n", ind,
          "  gv += ucl::WaveShuffleXor(gv, 2u);\n", ind,
          "  uv += ucl::WaveShuffleXor(uv, 2u);\n", ind,
          "  gv += ucl::WaveShuffleXor(gv, 1u);\n", ind,
          "  uv += ucl::WaveShuffleXor(uv, 1u);\n", ind,
          "  if (lane == 0 && s_out < args.inter_slices) {\n",
          EmitGatedActivation(use_gelu, absl::StrCat(ind, "    ")), ind,
          "    float4 res = act * uv;\n", ind,
          "    { args.out::type lrt_wv = ucl::Convert<args.out::type>(res); "
          "args.out.Write(lrt_wv, t_",
          c, ", k_", c, ", s_out); }\n", ind, "  }\n", ind, "}\n");
      if (guarded) absl::StrAppend(code, indent, "}\n");
    }
    return;
  }
  for (int c = 0; c < max_c; ++c) {
    const bool guarded = c >= unguarded_prefix;
    if (guarded) {
      absl::StrAppend(code, indent, "if (", c, " < cnt) { g_red[", c * 64,
                      " + tid] = g_", c, "; u_red[", c * 64, " + tid] = u_", c,
                      "; }\n");
    } else {
      absl::StrAppend(code, indent, "g_red[", c * 64, " + tid] = g_", c,
                      "; u_red[", c * 64, " + tid] = u_", c, ";\n");
    }
  }
  absl::StrAppend(code, indent, "ucl::SyncThreads<WorkGroup, Local>();\n",
                  indent, "if (lane == 0 && s_out < args.inter_slices) {\n",
                  indent, "  int base = sub_row * 16;\n");
  for (int c = 0; c < max_c; ++c) {
    const bool guarded = c >= unguarded_prefix;
    if (guarded) {
      absl::StrAppend(code, indent, "  if (", c, " < cnt) {\n");
    }
    const std::string ind =
        guarded ? absl::StrCat(indent, "    ") : absl::StrCat(indent, "  ");
    absl::StrAppend(
        code, ind, "{\n", ind, "  float4 gv = g_red[", c * 64,
        " + base]; float4 uv = u_red[", c * 64, " + base];\n", ind,
        "  for (int i = 1; i < 16; ++i) {\n", ind, "    gv += g_red[", c * 64,
        " + base + i]; uv += u_red[", c * 64, " + base + i];\n", ind, "  }\n",
        EmitGatedActivation(use_gelu, absl::StrCat(ind, "  ")), ind,
        "  float4 res = act * uv;\n", ind,
        "  { args.out::type lrt_wv = ucl::Convert<args.out::type>(res); "
        "args.out.Write(lrt_wv, t_",
        c, ", k_", c, ", s_out); }\n", ind, "}\n");
    if (guarded) absl::StrAppend(code, indent, "  }\n");
  }
  absl::StrAppend(code, indent, "}\n");
}

void AddDecodeMoeUpDedupOp(const SparseMoeLowering& m,
                           const MlDriftTensorHandle& uniq_exp,
                           const MlDriftTensorHandle& uniq_pairs) {
  MlDriftBuildContext& ctx = m.ctx;
  const ml_drift::GpuInfo& gpu_info = m.gpu_info;
  const int seq_len = m.seq_len;
  const int num_pairs = seq_len * m.top_k;
  const int up_groups_x = (m.inter_slices + 3) / 4;
  auto up_op = std::make_unique<FixedWorkgroupOp>(
      ml_drift::int3(up_groups_x * 64, num_pairs, 1), ml_drift::int3(64, 1, 1));
  up_op->AddSrcTensor("x", m.input.tensor_desc);
  up_op->AddSrcTensor("uniq_exp", uniq_exp.tensor_desc);
  up_op->AddSrcTensor("uniq_pairs", uniq_pairs.tensor_desc);
  up_op->AddSrcTensor("gate_w", m.gate_exps.weight_handle.tensor_desc);
  up_op->AddSrcTensor("up_w", m.up_exps.weight_handle.tensor_desc);
  std::vector<MlDriftTensorHandle> up_srcs = {m.input, uniq_exp, uniq_pairs,
                                              m.gate_exps.weight_handle,
                                              m.up_exps.weight_handle};
  const bool has_gate_zp = m.gate_exps.zero_point_handle.has_value();
  const bool has_up_zp = m.up_exps.zero_point_handle.has_value();
  if (m.gate_exps.scale_handle.has_value()) {
    up_op->AddSrcTensor("gate_s", m.gate_exps.scale_handle->tensor_desc);
    up_op->AddSrcTensor("up_s", m.up_exps.scale_handle->tensor_desc);
    up_srcs.push_back(*m.gate_exps.scale_handle);
    up_srcs.push_back(*m.up_exps.scale_handle);
  }
  if (has_gate_zp) {
    up_op->AddSrcTensor("gate_zp", m.gate_exps.zero_point_handle->tensor_desc);
    up_srcs.push_back(*m.gate_exps.zero_point_handle);
  }
  if (has_up_zp) {
    up_op->AddSrcTensor("up_zp", m.up_exps.zero_point_handle->tensor_desc);
    up_srcs.push_back(*m.up_exps.zero_point_handle);
  }
  up_op->AddDstTensor("out", m.exp_hidden.tensor_desc);
  up_op->args_.AddInt("d_slices", m.d_slices);
  up_op->args_.AddInt("inter_slices", m.inter_slices);
  up_op->args_.AddInt("moe_inter", m.moe_inter);

  const bool wave_up = SupportsExactWave32Shuffle(gpu_info);
  const bool fp_unpack = gpu_info.IsApiMetal() || gpu_info.IsApiOpenCl();
  std::string code;
  if (wave_up) {
    code = "#pragma OPENCL EXTENSION ucl_wave_simd: enable\n";
  }
  absl::StrAppend(
      &code, ReqdWorkGroupSize1D(gpu_info, 64),
      "MAIN_FUNCTION($0) {\n"
      "  int u = ucl::GetGroupId<1>();\n"
      "  int4 meta = args.uniq_exp.Read(u, 0, 0);\n"
      "  int exp_id = meta.x;\n"
      "  int cnt = meta.y;\n"
      "  if (cnt <= 0) {\n"
      "    return;\n"
      "  }\n"
      "  int tid = ucl::GetLocalId<0>();\n"
      "  int sub_row = tid / 16;\n"
      "  int lane = tid % 16;\n"
      "  int s_out = ucl::GetGroupId<0>() * 4 + sub_row;\n"
      "  args.x.SetBatchRef(0);\n"
      "  args.out.SetBatchRef(0);\n",
      wave_up
          ? ""
          : absl::StrCat("  __local float4 g_red[", seq_len * 64,
                         "];\n  __local float4 u_red[", seq_len * 64, "];\n"),
      "  int r0 = exp_id * args.moe_inter + "
      "min(s_out, args.inter_slices - 1) * 4;\n");
  AppendUnpackPairIds(&code, seq_len);

  auto emit_reduce_all = [&](absl::string_view indent, int max_c,
                             int unguarded_prefix) {
    AppendDedupUpReduceAndWrite(&code, indent, wave_up, m.data.use_gelu, max_c,
                                unguarded_prefix);
  };

  auto emit_row_scale_reads = [&](absl::string_view indent, int row_m) {
    const int gate_s_div = std::max(1, m.gate_exps.scale_blocks_per_group);
    const int up_s_div = std::max(1, m.up_exps.scale_blocks_per_group);
    const std::string blk = absl::StrCat("blk_", row_m);
    absl::StrAppend(&code, indent, "int ", blk, " = (r0 + ", row_m,
                    ") * args.blocks_per_row + b;\n");
    if (gate_s_div == 1 && up_s_div == 1) {
      absl::StrAppend(&code, indent, "int sc_", row_m, " = ", blk, " % 4;\n");
      AppendReadPaddedFloatScalar(&code, indent, absl::StrCat("gs_", row_m),
                                  "gate_s", blk, absl::StrCat("sc_", row_m));
      AppendReadPaddedFloatScalar(&code, indent, absl::StrCat("us_", row_m),
                                  "up_s", blk, absl::StrCat("sc_", row_m));
      if (has_gate_zp) {
        AppendReadPaddedFloatScalar(&code, indent, absl::StrCat("gzp_", row_m),
                                    "gate_zp", blk, absl::StrCat("sc_", row_m));
      }
      if (has_up_zp) {
        AppendReadPaddedFloatScalar(&code, indent, absl::StrCat("uzp_", row_m),
                                    "up_zp", blk, absl::StrCat("sc_", row_m));
      }
    } else {
      const std::string gs_idx = absl::StrCat("gs_idx_", row_m);
      const std::string gs_c = absl::StrCat("gs_c_", row_m);
      absl::StrAppend(&code, indent, "int ", gs_idx, " = ",
                      ScaleBlockIndexExpr(blk, gate_s_div), ";\n", indent,
                      "int ", gs_c, " = ", gs_idx, " & 3;\n");
      AppendReadPaddedFloatScalar(&code, indent, absl::StrCat("gs_", row_m),
                                  "gate_s", gs_idx, gs_c);
      if (has_gate_zp) {
        AppendReadPaddedFloatScalar(&code, indent, absl::StrCat("gzp_", row_m),
                                    "gate_zp", gs_idx, gs_c);
      }
      const std::string us_idx = absl::StrCat("us_idx_", row_m);
      const std::string us_c = absl::StrCat("us_c_", row_m);
      absl::StrAppend(&code, indent, "int ", us_idx, " = ",
                      ScaleBlockIndexExpr(blk, up_s_div), ";\n", indent, "int ",
                      us_c, " = ", us_idx, " & 3;\n");
      AppendReadPaddedFloatScalar(&code, indent, absl::StrCat("us_", row_m),
                                  "up_s", us_idx, us_c);
      if (has_up_zp) {
        AppendReadPaddedFloatScalar(&code, indent, absl::StrCat("uzp_", row_m),
                                    "up_zp", us_idx, us_c);
      }
    }
  };

  static constexpr char kComps[] = {'x', 'y', 'z', 'w'};
  if (m.gate_exps.mode == MoeWeightMode::kInt4Block32) {
    up_op->args_.AddInt("blocks_per_row", m.hidden_size / 32);
    // Single-token fast path (`cnt == 1`): identical 4-row/thread inner loop
    // to `AddDecodeMoeUpOp` so disjoint experts have zero overhead.
    absl::StrAppend(
        &code,
        "  if (cnt == 1) {\n"
        "    float g0 = 0.0f; float g1 = 0.0f; float g2 = 0.0f; "
        "float g3 = 0.0f;\n"
        "    float u0 = 0.0f; float u1 = 0.0f; float u2 = 0.0f; "
        "float u3 = 0.0f;\n"
        "    for (int b = lane; b < args.blocks_per_row; b += 16) {\n"
        "      int s_base = b * 8;\n"
        "      float4 x0 = ucl::Convert<float4>(args.x.Read(t_0, 0, s_base + "
        "0));\n"
        "      float4 x1 = ucl::Convert<float4>(args.x.Read(t_0, 0, s_base + "
        "1));\n"
        "      float4 x2 = ucl::Convert<float4>(args.x.Read(t_0, 0, s_base + "
        "2));\n"
        "      float4 x3 = ucl::Convert<float4>(args.x.Read(t_0, 0, s_base + "
        "3));\n"
        "      float4 x4 = ucl::Convert<float4>(args.x.Read(t_0, 0, s_base + "
        "4));\n"
        "      float4 x5 = ucl::Convert<float4>(args.x.Read(t_0, 0, s_base + "
        "5));\n"
        "      float4 x6 = ucl::Convert<float4>(args.x.Read(t_0, 0, s_base + "
        "6));\n"
        "      float4 x7 = ucl::Convert<float4>(args.x.Read(t_0, 0, s_base + "
        "7));\n");
    if (fp_unpack) AppendDeinterleaveX0To7(&code, "      ");
    if (has_gate_zp || has_up_zp) {
      absl::StrAppend(
          &code,
          "      float4 x_s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + "
          "x7));\n"
          "      float x_sum = (x_s4.x + x_s4.y) + (x_s4.z + x_s4.w);\n");
    }
    for (int row_m = 0; row_m < 4; ++row_m) {
      absl::StrAppend(&code, "      {\n");
      emit_row_scale_reads("        ", row_m);
      absl::StrAppend(&code, "        int4 gq = args.gate_w.Read(blk_", row_m,
                      ");\n"
                      "        int4 uq = args.up_w.Read(blk_",
                      row_m, ");\n");
      AppendInt4Block32DequantDot(
          &code, "        ", absl::StrCat("g", row_m), "gq",
          absl::StrCat("gs_", row_m),
          has_gate_zp ? absl::StrCat("gzp_", row_m) : "", &gpu_info);
      AppendInt4Block32DequantDot(&code, "        ", absl::StrCat("u", row_m),
                                  "uq", absl::StrCat("us_", row_m),
                                  has_up_zp ? absl::StrCat("uzp_", row_m) : "",
                                  &gpu_info);
      absl::StrAppend(&code, "      }\n");
    }
    absl::StrAppend(&code,
                    "    }\n"
                    "    float4 g_0 = ucl::Init<float4>(g0, g1, g2, g3);\n"
                    "    float4 u_0 = ucl::Init<float4>(u0, u1, u2, u3);\n");
    emit_reduce_all("    ", /*max_c=*/1, /*unguarded_prefix=*/1);
    absl::StrAppend(&code, "    return;\n  }\n");

    // Multi-token path (`2 <= cnt <= seq_len`): read and unpack `gate_w`/`up_w`
    // once per unique expert across all `cnt` tokens, while sharing each
    // token's activation read across all 4 rows (`m = 0..3`).
    for (int c = 0; c < seq_len; ++c) {
      absl::StrAppend(&code, "  float4 g_", c,
                      " = ucl::Init<float4>(0.0f); float4 u_", c,
                      " = ucl::Init<float4>(0.0f);\n");
    }
    absl::StrAppend(
        &code, "  for (int b = lane; b < args.blocks_per_row; b += 16) {\n",
        "    int s_base = b * 8;\n");
    for (int row_m = 0; row_m < 4; ++row_m) {
      emit_row_scale_reads("    ", row_m);
      absl::StrAppend(&code, "    int4 gq_", row_m, " = args.gate_w.Read(blk_",
                      row_m, ");\n    int4 uq_", row_m,
                      " = args.up_w.Read(blk_", row_m, ");\n");
    }
    for (int c = 0; c < seq_len; ++c) {
      absl::StrAppend(&code, "    float4 gb_", c,
                      " = ucl::Init<float4>(0.0f); float4 ub_", c,
                      " = ucl::Init<float4>(0.0f);\n");
      if (has_gate_zp || has_up_zp) {
        absl::StrAppend(&code, "    float xsum_", c, " = 0.0f;\n");
      }
    }
    for (int w = 0; w < 4; ++w) {
      const absl::string_view comp(&kComps[w], 1);
      absl::StrAppend(&code, "    {\n");
      for (int c = 0; c < seq_len; ++c) {
        absl::StrAppend(&code, "      float4 xa_", c,
                        " = ucl::Init<float4>(0.0f); float4 xb_", c,
                        " = ucl::Init<float4>(0.0f);\n");
        const std::string cond =
            c < 2 ? "" : absl::StrCat("      if (", c, " < cnt) {\n");
        const std::string ind = c < 2 ? "      " : "        ";
        absl::StrAppend(&code, cond, ind, "{\n", ind,
                        "  float4 a = ucl::Convert<float4>(args.x.Read(t_", c,
                        ", 0, s_base + ", w * 2, "));\n", ind,
                        "  float4 d = ucl::Convert<float4>(args.x.Read(t_", c,
                        ", 0, s_base + ", w * 2 + 1, "));\n");
        if (has_gate_zp || has_up_zp) {
          absl::StrAppend(&code, ind, "  float4 xs = a + d;\n", ind, "  xsum_",
                          c, " += (xs.x + xs.y) + (xs.z + xs.w);\n");
        }
        if (fp_unpack) {
          absl::StrAppend(&code, ind, "  xa_", c,
                          " = ucl::Init<float4>(a.x, a.z, d.x, d.z);\n", ind,
                          "  xb_", c,
                          " = ucl::Init<float4>(a.y, a.w, d.y, d.w);\n");
        } else {
          absl::StrAppend(&code, ind, "  xa_", c, " = a; xb_", c, " = d;\n");
        }
        absl::StrAppend(&code, ind, "}\n", c < 2 ? "" : "      }\n");
      }
      for (int row_m = 0; row_m < 4; ++row_m) {
        const absl::string_view mcomp(&kComps[row_m], 1);
        absl::StrAppend(&code, "      {\n");
        AppendInt4WordUnpack(&code, "        ",
                             absl::StrCat("gq_", row_m, ".", comp), "gwa",
                             "gwb", gpu_info);
        for (int c = 0; c < seq_len; ++c) {
          if (c >= 2) absl::StrAppend(&code, "        if (", c, " < cnt) {\n");
          const absl::string_view ind = c < 2 ? "        " : "          ";
          absl::StrAppend(&code, ind, "gb_", c, ".", mcomp, " += dot(gwa, xa_",
                          c, ") + dot(gwb, xb_", c, ");\n");
          if (c >= 2) absl::StrAppend(&code, "        }\n");
        }
        absl::StrAppend(&code, "      }\n      {\n");
        AppendInt4WordUnpack(&code, "        ",
                             absl::StrCat("uq_", row_m, ".", comp), "uwa",
                             "uwb", gpu_info);
        for (int c = 0; c < seq_len; ++c) {
          if (c >= 2) absl::StrAppend(&code, "        if (", c, " < cnt) {\n");
          const absl::string_view ind = c < 2 ? "        " : "          ";
          absl::StrAppend(&code, ind, "ub_", c, ".", mcomp, " += dot(uwa, xa_",
                          c, ") + dot(uwb, xb_", c, ");\n");
          if (c >= 2) absl::StrAppend(&code, "        }\n");
        }
        absl::StrAppend(&code, "      }\n");
      }
      absl::StrAppend(&code, "    }\n");
    }
    absl::StrAppend(&code,
                    "    float4 gs_v = ucl::Init<float4>(gs_0, gs_1, gs_2, "
                    "gs_3);\n"
                    "    float4 us_v = ucl::Init<float4>(us_0, us_1, us_2, "
                    "us_3);\n");
    if (has_gate_zp) {
      absl::StrAppend(&code,
                      "    float4 gzp_v = ucl::Init<float4>(gzp_0, gzp_1, "
                      "gzp_2, gzp_3);\n");
    }
    if (has_up_zp) {
      absl::StrAppend(&code,
                      "    float4 uzp_v = ucl::Init<float4>(uzp_0, uzp_1, "
                      "uzp_2, uzp_3);\n");
    }
    for (int c = 0; c < seq_len; ++c) {
      if (c >= 2) absl::StrAppend(&code, "    if (", c, " < cnt) {\n");
      const absl::string_view ind = c < 2 ? "    " : "      ";
      absl::StrAppend(&code, ind, "g_", c, " += gs_v * (gb_", c,
                      has_gate_zp ? absl::StrCat(" - gzp_v * xsum_", c) : "",
                      ");\n", ind, "u_", c, " += us_v * (ub_", c,
                      has_up_zp ? absl::StrCat(" - uzp_v * xsum_", c) : "",
                      ");\n");
      if (c >= 2) absl::StrAppend(&code, "    }\n");
    }
    absl::StrAppend(&code, "  }\n");
    emit_reduce_all("  ", seq_len, /*unguarded_prefix=*/2);
  } else if (m.gate_exps.mode == MoeWeightMode::kInt8PerChannel) {
    up_op->args_.AddInt("packs_per_row", m.hidden_size / 16);
    for (int c = 0; c < seq_len; ++c) {
      absl::StrAppend(&code, "  float4 g_", c,
                      " = ucl::Init<float4>(0.0f); float4 u_", c,
                      " = ucl::Init<float4>(0.0f);\n");
    }
    absl::StrAppend(&code,
                    "  for (int p = lane; p < args.packs_per_row; p += 16) {\n"
                    "    int s_base = p * 4;\n");
    for (int row_m = 0; row_m < 4; ++row_m) {
      absl::StrAppend(
          &code, "    int4 gq_", row_m, " = args.gate_w.Read((r0 + ", row_m,
          ") * args.packs_per_row + p);\n    int4 uq_", row_m,
          " = args.up_w.Read((r0 + ", row_m, ") * args.packs_per_row + p);\n");
    }
    for (int w = 0; w < 4; ++w) {
      const absl::string_view comp(&kComps[w], 1);
      absl::StrAppend(&code, "    {\n");
      for (int c = 0; c < seq_len; ++c) {
        absl::StrAppend(&code, "      float4 xv_", c,
                        " = ucl::Init<float4>(0.0f);\n");
        if (c > 0) absl::StrAppend(&code, "      if (", c, " < cnt) {\n");
        const absl::string_view ind = c == 0 ? "      " : "        ";
        absl::StrAppend(&code, ind, "xv_", c,
                        " = ucl::Convert<float4>(args.x.Read(t_", c,
                        ", 0, s_base + ", w, "));\n");
        if (c > 0) absl::StrAppend(&code, "      }\n");
      }
      for (int row_m = 0; row_m < 4; ++row_m) {
        const absl::string_view mcomp(&kComps[row_m], 1);
        absl::StrAppend(
            &code, "      {\n",
            "        float4 gw = ucl::Convert<float4>(ucl::Init<int4>((gq_",
            row_m, ".", comp, " << 24u) >> 24u, (gq_", row_m, ".", comp,
            " << 16u) >> 24u, (gq_", row_m, ".", comp, " << 8u) >> 24u, gq_",
            row_m, ".", comp, " >> 24u));\n",
            "        float4 uw = ucl::Convert<float4>(ucl::Init<int4>((uq_",
            row_m, ".", comp, " << 24u) >> 24u, (uq_", row_m, ".", comp,
            " << 16u) >> 24u, (uq_", row_m, ".", comp, " << 8u) >> 24u, uq_",
            row_m, ".", comp, " >> 24u));\n");
        for (int c = 0; c < seq_len; ++c) {
          if (c > 0) absl::StrAppend(&code, "        if (", c, " < cnt) {\n");
          const absl::string_view ind = c == 0 ? "        " : "          ";
          absl::StrAppend(&code, ind, "g_", c, ".", mcomp, " += dot(xv_", c,
                          ", gw);\n", ind, "u_", c, ".", mcomp, " += dot(xv_",
                          c, ", uw);\n");
          if (c > 0) absl::StrAppend(&code, "        }\n");
        }
        absl::StrAppend(&code, "      }\n");
      }
      absl::StrAppend(&code, "    }\n");
    }
    absl::StrAppend(
        &code,
        "  }\n"
        "  float4 gs_v = ucl::Convert<float4>(args.gate_s.Read(r0 / 4));\n"
        "  float4 us_v = ucl::Convert<float4>(args.up_s.Read(r0 / 4));\n");
    for (int c = 0; c < seq_len; ++c) {
      absl::StrAppend(&code, "  g_", c, " *= gs_v; u_", c, " *= us_v;\n");
    }
    emit_reduce_all("  ", seq_len, /*unguarded_prefix=*/1);
  } else {
    for (int c = 0; c < seq_len; ++c) {
      absl::StrAppend(&code, "  float4 g_", c,
                      " = ucl::Init<float4>(0.0f); float4 u_", c,
                      " = ucl::Init<float4>(0.0f);\n");
    }
    absl::StrAppend(&code,
                    "  for (int s = lane; s < args.d_slices; s += 16) {\n");
    for (int c = 0; c < seq_len; ++c) {
      absl::StrAppend(&code, "    float4 xv_", c,
                      " = ucl::Init<float4>(0.0f);\n");
      if (c > 0) absl::StrAppend(&code, "    if (", c, " < cnt) {\n");
      const absl::string_view ind = c == 0 ? "    " : "      ";
      absl::StrAppend(&code, ind, "xv_", c,
                      " = ucl::Convert<float4>(args.x.Read(t_", c,
                      ", 0, s));\n");
      if (c > 0) absl::StrAppend(&code, "    }\n");
    }
    for (int row_m = 0; row_m < 4; ++row_m) {
      const absl::string_view mcomp(&kComps[row_m], 1);
      absl::StrAppend(&code, "    {\n",
                      "      float4 gw = ucl::Convert<float4>(args.gate_w.Read("
                      "(r0 + ",
                      row_m, ") * args.d_slices + s));\n",
                      "      float4 uw = ucl::Convert<float4>(args.up_w.Read("
                      "(r0 + ",
                      row_m, ") * args.d_slices + s));\n");
      for (int c = 0; c < seq_len; ++c) {
        if (c > 0) absl::StrAppend(&code, "      if (", c, " < cnt) {\n");
        const absl::string_view ind = c == 0 ? "      " : "        ";
        absl::StrAppend(&code, ind, "g_", c, ".", mcomp, " += dot(xv_", c,
                        ", gw);\n", ind, "u_", c, ".", mcomp, " += dot(xv_", c,
                        ", uw);\n");
        if (c > 0) absl::StrAppend(&code, "      }\n");
      }
      absl::StrAppend(&code, "    }\n");
    }
    absl::StrAppend(&code, "  }\n");
    emit_reduce_all("  ", seq_len, /*unguarded_prefix=*/1);
  }
  absl::StrAppend(&code, "}\n");
  if (wave_up) ResolveWaveSimd(gpu_info, &code);
  up_op->code_ = std::move(code);
  ctx.gpu_model_builder->AddGpuOperation(
      up_srcs, {m.exp_hidden}, std::move(up_op), "moe_up_swiglu_dedup");
}

MlDriftTensorHandle AddDecodeMoeDownDedupOp(
    const SparseMoeLowering& m, const MlDriftTensorHandle& uniq_exp,
    const MlDriftTensorHandle& uniq_pairs) {
  MlDriftBuildContext& ctx = m.ctx;
  const ml_drift::GpuInfo& gpu_info = m.gpu_info;
  const int seq_len = m.seq_len;
  const int num_pairs = seq_len * m.top_k;
  ml_drift::TensorDescriptor pair_out_desc =
      ml_drift::CreateHwcTensorDescriptor(
          m.float_type, ml_drift::TensorStorageType::kBuffer,
          ml_drift::HWC(m.top_k, seq_len, m.hidden_size));
  MlDriftTensorHandle pair_out =
      ctx.gpu_model_builder->AddTensor(pair_out_desc);

  // 8 threads per output slice (4 output rows), 8 output slices per 64-thread
  // workgroup (4x fewer workgroups and 4x activation reuse vs 1 row/thread).
  const int down_groups_x = (m.d_slices + 7) / 8;
  auto down_op = std::make_unique<FixedWorkgroupOp>(
      ml_drift::int3(down_groups_x * 64, num_pairs, 1),
      ml_drift::int3(64, 1, 1));
  down_op->AddSrcTensor("hidden", m.exp_hidden.tensor_desc);
  down_op->AddSrcTensor("uniq_exp", uniq_exp.tensor_desc);
  down_op->AddSrcTensor("uniq_pairs", uniq_pairs.tensor_desc);
  down_op->AddSrcTensor("down_w", m.down_exps.weight_handle.tensor_desc);
  std::vector<MlDriftTensorHandle> down_srcs = {
      m.exp_hidden, uniq_exp, uniq_pairs, m.down_exps.weight_handle};
  const bool has_down_zp = m.down_exps.zero_point_handle.has_value();
  if (m.down_exps.scale_handle.has_value()) {
    down_op->AddSrcTensor("down_s", m.down_exps.scale_handle->tensor_desc);
    down_srcs.push_back(*m.down_exps.scale_handle);
  }
  if (has_down_zp) {
    down_op->AddSrcTensor("down_zp",
                          m.down_exps.zero_point_handle->tensor_desc);
    down_srcs.push_back(*m.down_exps.zero_point_handle);
  }
  down_op->AddDstTensor("out", pair_out.tensor_desc);
  down_op->args_.AddInt("d_slices", m.d_slices);
  down_op->args_.AddInt("inter_slices", m.inter_slices);
  down_op->args_.AddInt("hidden_size", m.hidden_size);

  const bool wave_down = SupportsExactWave32Shuffle(gpu_info);
  const bool fp_unpack = gpu_info.IsApiMetal() || gpu_info.IsApiOpenCl();
  std::string code;
  if (wave_down) {
    code = "#pragma OPENCL EXTENSION ucl_wave_simd: enable\n";
  }
  absl::StrAppend(
      &code, ReqdWorkGroupSize1D(gpu_info, 64),
      "MAIN_FUNCTION($0) {\n"
      "  int u = ucl::GetGroupId<1>();\n"
      "  int4 meta = args.uniq_exp.Read(u, 0, 0);\n"
      "  int exp_id = meta.x;\n"
      "  int cnt = meta.y;\n"
      "  if (cnt <= 0) {\n"
      "    return;\n"
      "  }\n"
      "  int tid = ucl::GetLocalId<0>();\n"
      "  int sub_row = tid / 8;\n"
      "  int lane = tid % 8;\n"
      "  int s_d = ucl::GetGroupId<0>() * 8 + sub_row;\n"
      "  args.hidden.SetBatchRef(0);\n",
      wave_down ? ""
                : absl::StrCat("  __local float4 d_red[", seq_len * 64, "];\n"),
      "  int r0 = exp_id * args.hidden_size + "
      "min(s_d, args.d_slices - 1) * 4;\n");
  AppendUnpackPairIds(&code, seq_len);

  auto emit_reduce_all = [&](absl::string_view indent, int max_c,
                             int unguarded_prefix) {
    if (wave_down) {
      for (int c = 0; c < max_c; ++c) {
        const bool guarded = c >= unguarded_prefix;
        if (guarded) absl::StrAppend(&code, indent, "if (", c, " < cnt) {\n");
        const std::string ind =
            guarded ? absl::StrCat(indent, "  ") : std::string(indent);
        absl::StrAppend(
            &code, ind, "{\n", ind, "  float4 dv = d_", c, ";\n", ind,
            "  dv += ucl::WaveShuffleXor(dv, 4u);\n", ind,
            "  dv += ucl::WaveShuffleXor(dv, 2u);\n", ind,
            "  dv += ucl::WaveShuffleXor(dv, 1u);\n", ind,
            "  if (lane == 0 && s_d < args.d_slices) {\n", ind,
            "    { args.out::type lrt_wv = ucl::Convert<args.out::type>(dv); "
            "args.out.Write(lrt_wv, t_",
            c, ", k_", c, ", s_d); }\n", ind, "  }\n", ind, "}\n");
        if (guarded) absl::StrAppend(&code, indent, "}\n");
      }
    } else {
      for (int c = 0; c < max_c; ++c) {
        const bool guarded = c >= unguarded_prefix;
        if (guarded) {
          absl::StrAppend(&code, indent, "if (", c, " < cnt) { d_red[", c * 64,
                          " + tid] = d_", c, "; }\n");
        } else {
          absl::StrAppend(&code, indent, "d_red[", c * 64, " + tid] = d_", c,
                          ";\n");
        }
      }
      absl::StrAppend(&code, indent, "ucl::SyncThreads<WorkGroup, Local>();\n",
                      indent, "if (lane == 0 && s_d < args.d_slices) {\n",
                      indent, "  int base = sub_row * 8;\n");
      for (int c = 0; c < max_c; ++c) {
        const bool guarded = c >= unguarded_prefix;
        if (guarded) {
          absl::StrAppend(&code, indent, "  if (", c, " < cnt) {\n");
        }
        const std::string ind =
            guarded ? absl::StrCat(indent, "    ") : absl::StrCat(indent, "  ");
        absl::StrAppend(
            &code, ind, "{\n", ind, "  float4 dv = d_red[", c * 64,
            " + base];\n", ind, "  for (int i = 1; i < 8; ++i) {\n", ind,
            "    dv += d_red[", c * 64, " + base + i];\n", ind, "  }\n", ind,
            "  { args.out::type lrt_wv = ucl::Convert<args.out::type>(dv); "
            "args.out.Write(lrt_wv, t_",
            c, ", k_", c, ", s_d); }\n", ind, "}\n");
        if (guarded) absl::StrAppend(&code, indent, "  }\n");
      }
      absl::StrAppend(&code, indent, "}\n");
    }
  };

  auto emit_row_scale_read = [&](absl::string_view indent, int row_m) {
    const int down_s_div = std::max(1, m.down_exps.scale_blocks_per_group);
    const std::string blk = absl::StrCat("blk_", row_m);
    absl::StrAppend(&code, indent, "int ", blk, " = (r0 + ", row_m,
                    ") * args.blocks_per_row + b;\n");
    if (down_s_div == 1) {
      absl::StrAppend(&code, indent, "int sc_", row_m, " = ", blk, " % 4;\n");
      AppendReadPaddedFloatScalar(&code, indent, absl::StrCat("ds_", row_m),
                                  "down_s", blk, absl::StrCat("sc_", row_m));
      if (has_down_zp) {
        AppendReadPaddedFloatScalar(&code, indent, absl::StrCat("dzp_", row_m),
                                    "down_zp", blk, absl::StrCat("sc_", row_m));
      }
    } else {
      const std::string ds_idx = absl::StrCat("ds_idx_", row_m);
      const std::string ds_c = absl::StrCat("ds_c_", row_m);
      absl::StrAppend(&code, indent, "int ", ds_idx, " = ",
                      ScaleBlockIndexExpr(blk, down_s_div), ";\n", indent,
                      "int ", ds_c, " = ", ds_idx, " & 3;\n");
      AppendReadPaddedFloatScalar(&code, indent, absl::StrCat("ds_", row_m),
                                  "down_s", ds_idx, ds_c);
      if (has_down_zp) {
        AppendReadPaddedFloatScalar(&code, indent, absl::StrCat("dzp_", row_m),
                                    "down_zp", ds_idx, ds_c);
      }
    }
  };

  static constexpr char kComps[] = {'x', 'y', 'z', 'w'};
  if (m.down_exps.mode == MoeWeightMode::kInt4Block32) {
    down_op->args_.AddInt("blocks_per_row", m.moe_inter / 32);
    absl::StrAppend(
        &code,
        "  if (cnt == 1) {\n"
        "    float d0 = 0.0f; float d1 = 0.0f; float d2 = 0.0f; "
        "float d3 = 0.0f;\n"
        "    for (int b = lane; b < args.blocks_per_row; b += 8) {\n"
        "      int s_base = b * 8;\n"
        "      float4 x0 = ucl::Convert<float4>(args.hidden.Read(t_0, k_0, "
        "s_base + 0));\n"
        "      float4 x1 = ucl::Convert<float4>(args.hidden.Read(t_0, k_0, "
        "s_base + 1));\n"
        "      float4 x2 = ucl::Convert<float4>(args.hidden.Read(t_0, k_0, "
        "s_base + 2));\n"
        "      float4 x3 = ucl::Convert<float4>(args.hidden.Read(t_0, k_0, "
        "s_base + 3));\n"
        "      float4 x4 = ucl::Convert<float4>(args.hidden.Read(t_0, k_0, "
        "s_base + 4));\n"
        "      float4 x5 = ucl::Convert<float4>(args.hidden.Read(t_0, k_0, "
        "s_base + 5));\n"
        "      float4 x6 = ucl::Convert<float4>(args.hidden.Read(t_0, k_0, "
        "s_base + 6));\n"
        "      float4 x7 = ucl::Convert<float4>(args.hidden.Read(t_0, k_0, "
        "s_base + 7));\n");
    if (fp_unpack) AppendDeinterleaveX0To7(&code, "      ");
    if (has_down_zp) {
      absl::StrAppend(
          &code,
          "      float4 x_s4 = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + "
          "x7));\n"
          "      float x_sum = (x_s4.x + x_s4.y) + (x_s4.z + x_s4.w);\n");
    }
    for (int row_m = 0; row_m < 4; ++row_m) {
      absl::StrAppend(&code, "      {\n");
      emit_row_scale_read("        ", row_m);
      absl::StrAppend(&code, "        int4 dq = args.down_w.Read(blk_", row_m,
                      ");\n");
      AppendInt4Block32DequantDot(
          &code, "        ", absl::StrCat("d", row_m), "dq",
          absl::StrCat("ds_", row_m),
          has_down_zp ? absl::StrCat("dzp_", row_m) : "", &gpu_info);
      absl::StrAppend(&code, "      }\n");
    }
    absl::StrAppend(&code,
                    "    }\n"
                    "    float4 d_0 = ucl::Init<float4>(d0, d1, d2, d3);\n");
    emit_reduce_all("    ", /*max_c=*/1, /*unguarded_prefix=*/1);
    absl::StrAppend(&code, "    return;\n  }\n");

    for (int c = 0; c < seq_len; ++c) {
      absl::StrAppend(&code, "  float4 d_", c, " = ucl::Init<float4>(0.0f);\n");
    }
    absl::StrAppend(&code,
                    "  for (int b = lane; b < args.blocks_per_row; b += 8) {\n",
                    "    int s_base = b * 8;\n");
    for (int row_m = 0; row_m < 4; ++row_m) {
      emit_row_scale_read("    ", row_m);
      absl::StrAppend(&code, "    int4 dq_", row_m, " = args.down_w.Read(blk_",
                      row_m, ");\n");
    }
    for (int c = 0; c < seq_len; ++c) {
      absl::StrAppend(&code, "    float4 db_", c,
                      " = ucl::Init<float4>(0.0f);\n");
      if (has_down_zp) {
        absl::StrAppend(&code, "    float xsum_", c, " = 0.0f;\n");
      }
    }
    for (int w = 0; w < 4; ++w) {
      const absl::string_view comp(&kComps[w], 1);
      absl::StrAppend(&code, "    {\n");
      for (int c = 0; c < seq_len; ++c) {
        absl::StrAppend(&code, "      float4 xa_", c,
                        " = ucl::Init<float4>(0.0f); float4 xb_", c,
                        " = ucl::Init<float4>(0.0f);\n");
        const std::string cond =
            c < 2 ? "" : absl::StrCat("      if (", c, " < cnt) {\n");
        const std::string ind = c < 2 ? "      " : "        ";
        absl::StrAppend(&code, cond, ind, "{\n", ind,
                        "  float4 a = ucl::Convert<float4>(args.hidden.Read(t_",
                        c, ", k_", c, ", s_base + ", w * 2, "));\n", ind,
                        "  float4 d = ucl::Convert<float4>(args.hidden.Read(t_",
                        c, ", k_", c, ", s_base + ", w * 2 + 1, "));\n");
        if (has_down_zp) {
          absl::StrAppend(&code, ind, "  float4 xs = a + d;\n", ind, "  xsum_",
                          c, " += (xs.x + xs.y) + (xs.z + xs.w);\n");
        }
        if (fp_unpack) {
          absl::StrAppend(&code, ind, "  xa_", c,
                          " = ucl::Init<float4>(a.x, a.z, d.x, d.z);\n", ind,
                          "  xb_", c,
                          " = ucl::Init<float4>(a.y, a.w, d.y, d.w);\n");
        } else {
          absl::StrAppend(&code, ind, "  xa_", c, " = a; xb_", c, " = d;\n");
        }
        absl::StrAppend(&code, ind, "}\n", c < 2 ? "" : "      }\n");
      }
      for (int row_m = 0; row_m < 4; ++row_m) {
        const absl::string_view mcomp(&kComps[row_m], 1);
        absl::StrAppend(&code, "      {\n");
        AppendInt4WordUnpack(&code, "        ",
                             absl::StrCat("dq_", row_m, ".", comp), "dwa",
                             "dwb", gpu_info);
        for (int c = 0; c < seq_len; ++c) {
          if (c >= 2) absl::StrAppend(&code, "        if (", c, " < cnt) {\n");
          const absl::string_view ind = c < 2 ? "        " : "          ";
          absl::StrAppend(&code, ind, "db_", c, ".", mcomp, " += dot(dwa, xa_",
                          c, ") + dot(dwb, xb_", c, ");\n");
          if (c >= 2) absl::StrAppend(&code, "        }\n");
        }
        absl::StrAppend(&code, "      }\n");
      }
      absl::StrAppend(&code, "    }\n");
    }
    absl::StrAppend(&code,
                    "    float4 ds_v = ucl::Init<float4>(ds_0, ds_1, ds_2, "
                    "ds_3);\n");
    if (has_down_zp) {
      absl::StrAppend(&code,
                      "    float4 dzp_v = ucl::Init<float4>(dzp_0, dzp_1, "
                      "dzp_2, dzp_3);\n");
    }
    for (int c = 0; c < seq_len; ++c) {
      if (c >= 2) absl::StrAppend(&code, "    if (", c, " < cnt) {\n");
      const absl::string_view ind = c < 2 ? "    " : "      ";
      absl::StrAppend(&code, ind, "d_", c, " += ds_v * (db_", c,
                      has_down_zp ? absl::StrCat(" - dzp_v * xsum_", c) : "",
                      ");\n");
      if (c >= 2) absl::StrAppend(&code, "    }\n");
    }
    absl::StrAppend(&code, "  }\n");
    emit_reduce_all("  ", seq_len, /*unguarded_prefix=*/2);
  } else if (m.down_exps.mode == MoeWeightMode::kInt8PerChannel) {
    down_op->args_.AddInt("packs_per_row", m.moe_inter / 16);
    for (int c = 0; c < seq_len; ++c) {
      absl::StrAppend(&code, "  float4 d_", c, " = ucl::Init<float4>(0.0f);\n");
    }
    absl::StrAppend(&code,
                    "  for (int p = lane; p < args.packs_per_row; p += 8) {\n"
                    "    int s_base = p * 4;\n");
    for (int row_m = 0; row_m < 4; ++row_m) {
      absl::StrAppend(&code, "    int4 dq_", row_m,
                      " = args.down_w.Read((r0 + ", row_m,
                      ") * args.packs_per_row + p);\n");
    }
    for (int w = 0; w < 4; ++w) {
      const absl::string_view comp(&kComps[w], 1);
      absl::StrAppend(&code, "    {\n");
      for (int c = 0; c < seq_len; ++c) {
        absl::StrAppend(&code, "      float4 xv_", c,
                        " = ucl::Init<float4>(0.0f);\n");
        if (c > 0) absl::StrAppend(&code, "      if (", c, " < cnt) {\n");
        const absl::string_view ind = c == 0 ? "      " : "        ";
        absl::StrAppend(&code, ind, "xv_", c,
                        " = ucl::Convert<float4>(args.hidden.Read(t_", c,
                        ", k_", c, ", s_base + ", w, "));\n");
        if (c > 0) absl::StrAppend(&code, "      }\n");
      }
      for (int row_m = 0; row_m < 4; ++row_m) {
        const absl::string_view mcomp(&kComps[row_m], 1);
        absl::StrAppend(
            &code, "      {\n",
            "        float4 dw = ucl::Convert<float4>(ucl::Init<int4>((dq_",
            row_m, ".", comp, " << 24u) >> 24u, (dq_", row_m, ".", comp,
            " << 16u) >> 24u, (dq_", row_m, ".", comp, " << 8u) >> 24u, dq_",
            row_m, ".", comp, " >> 24u));\n");
        for (int c = 0; c < seq_len; ++c) {
          if (c > 0) absl::StrAppend(&code, "        if (", c, " < cnt) {\n");
          const absl::string_view ind = c == 0 ? "        " : "          ";
          absl::StrAppend(&code, ind, "d_", c, ".", mcomp, " += dot(xv_", c,
                          ", dw);\n");
          if (c > 0) absl::StrAppend(&code, "        }\n");
        }
        absl::StrAppend(&code, "      }\n");
      }
      absl::StrAppend(&code, "    }\n");
    }
    absl::StrAppend(
        &code,
        "  }\n"
        "  float4 ds_v = ucl::Convert<float4>(args.down_s.Read(r0 / 4));\n");
    for (int c = 0; c < seq_len; ++c) {
      absl::StrAppend(&code, "  d_", c, " *= ds_v;\n");
    }
    emit_reduce_all("  ", seq_len, /*unguarded_prefix=*/1);
  } else {
    for (int c = 0; c < seq_len; ++c) {
      absl::StrAppend(&code, "  float4 d_", c, " = ucl::Init<float4>(0.0f);\n");
    }
    absl::StrAppend(&code,
                    "  for (int s = lane; s < args.inter_slices; s += 8) {\n");
    for (int c = 0; c < seq_len; ++c) {
      absl::StrAppend(&code, "    float4 xv_", c,
                      " = ucl::Init<float4>(0.0f);\n");
      if (c > 0) absl::StrAppend(&code, "    if (", c, " < cnt) {\n");
      const absl::string_view ind = c == 0 ? "    " : "      ";
      absl::StrAppend(&code, ind, "xv_", c,
                      " = ucl::Convert<float4>(args.hidden.Read(t_", c, ", k_",
                      c, ", s));\n");
      if (c > 0) absl::StrAppend(&code, "    }\n");
    }
    for (int row_m = 0; row_m < 4; ++row_m) {
      const absl::string_view mcomp(&kComps[row_m], 1);
      absl::StrAppend(
          &code, "    {\n",
          "      float4 dw = ucl::Convert<float4>(args.down_w.Read((r0 + ",
          row_m, ") * args.inter_slices + s));\n");
      for (int c = 0; c < seq_len; ++c) {
        if (c > 0) absl::StrAppend(&code, "      if (", c, " < cnt) {\n");
        const absl::string_view ind = c == 0 ? "      " : "        ";
        absl::StrAppend(&code, ind, "d_", c, ".", mcomp, " += dot(xv_", c,
                        ", dw);\n");
        if (c > 0) absl::StrAppend(&code, "      }\n");
      }
      absl::StrAppend(&code, "    }\n");
    }
    absl::StrAppend(&code, "  }\n");
    emit_reduce_all("  ", seq_len, /*unguarded_prefix=*/1);
  }
  absl::StrAppend(&code, "}\n");
  if (wave_down) ResolveWaveSimd(gpu_info, &code);
  down_op->code_ = std::move(code);
  ctx.gpu_model_builder->AddGpuOperation(down_srcs, {pair_out},
                                         std::move(down_op), "moe_down_dedup");
  return pair_out;
}
}  // namespace

absl::Status OpMixin<SparseMoeGatedMlpOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(const SparseMoeGatedMlpOperation& data,
                              op.As<SparseMoeGatedMlpOperation>());
  // Required base inputs (indices 0..4):
  //   0: `input`       ([1, B, S, hidden_size])
  //   1: `router_gate` ([num_experts, hidden_size])
  //   2: `gate_exps`   ([num_experts * moe_inter, hidden_size])
  //   3: `up_exps`     ([num_experts * moe_inter, hidden_size])
  //   4: `down_exps`   ([num_experts * hidden_size, moe_inter])
  // Followed by up to 3 general sparse-MoE routing inputs (`expert_bias` for
  // bias-assisted top-k selection, `router_input` when the router consumes a
  // separately normalized/scaled stream as in parallel attention+MoE blocks,
  // and `per_expert_scale` for per-expert output scaling) so model-specific
  // norm/residual wiring remains in `<model>_graph.h` while the router kernel
  // folds bias and scale without extra dispatches.
  constexpr size_t kInputIdx = 0;
  constexpr size_t kRouterGateIdx = 1;
  constexpr size_t kGateExpsIdx = 2;
  constexpr size_t kUpExpsIdx = 3;
  constexpr size_t kDownExpsIdx = 4;
  constexpr size_t kNumBaseMoeInputs = 5;
  const size_t expected_inputs = kNumBaseMoeInputs +
                                 (data.has_expert_bias ? 1 : 0) +
                                 (data.has_separate_router_input ? 1 : 0) +
                                 (data.has_per_expert_scale ? 1 : 0);
  if (op.inputs.size() != expected_inputs) {
    return absl::InvalidArgumentError(
        absl::StrCat("SparseMoeGatedMlp expects ", expected_inputs,
                     " inputs, got ", op.inputs.size()));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.size() != 1) {
    return absl::InvalidArgumentError(absl::StrCat(
        "SparseMoeGatedMlp expects 1 output, got ", outputs.size()));
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(auto input,
                              GetTensorHandle(ctx, op.inputs[kInputIdx]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto out, GetTensorHandle(ctx, outputs[0]));

  const ml_drift::BHWC in_shape = input.tensor_desc.GetBHWCShape();
  const int batch = in_shape.h;
  const int seq_len = in_shape.w;
  const int hidden_size = data.hidden_size;
  const int moe_inter = data.moe_intermediate_size;
  const int num_experts = data.num_experts;
  const int top_k = data.num_experts_per_tok;
  if (in_shape.b != 1 || batch <= 0 || seq_len <= 0 ||
      in_shape.c != hidden_size || hidden_size <= 0 || hidden_size % 4 != 0 ||
      moe_inter <= 0 || moe_inter % 4 != 0 || num_experts <= 0 ||
      num_experts > 256 || top_k <= 0 || top_k > num_experts || top_k > 32) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Invalid SparseMoeGatedMlp dimensions: in_shape=(", in_shape.b, ",",
        in_shape.h, ",", in_shape.w, ",", in_shape.c,
        "), hidden_size=", hidden_size, ", moe_intermediate_size=", moe_inter,
        ", num_experts=", num_experts, ", num_experts_per_tok=", top_k));
  }
  // The intermediate tensors, the expert weight rows and the kernels below
  // index these products in 32-bit `int`.
  constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
  if (int64_t{seq_len} * top_k > kMaxInt ||
      int64_t{batch} * seq_len * top_k > kMaxInt ||
      int64_t{num_experts} * moe_inter > kMaxInt ||
      int64_t{num_experts} * hidden_size > kMaxInt) {
    return absl::InvalidArgumentError(absl::StrCat(
        "SparseMoeGatedMlp sizes overflow int: batch=", batch, ", seq_len=",
        seq_len, ", num_experts_per_tok=", top_k, ", num_experts=", num_experts,
        ", moe_intermediate_size=", moe_inter, ", hidden_size=", hidden_size));
  }
  const int d_slices = hidden_size / 4;
  const int inter_slices = moe_inter / 4;
  const int k_slices = (top_k + 3) / 4;
  const int k_padded4 = k_slices * 4;
  if (!HasHwcOrBhwcLayout(input.tensor_desc) ||
      !HasHwcOrBhwcLayout(out.tensor_desc) ||
      out.tensor_desc.GetBHWCShape() != in_shape) {
    return absl::InvalidArgumentError(
        "SparseMoeGatedMlp input and out must have matching HWC/BHWC shapes");
  }
  // The token-grouped kernels index `(token, slot)` pairs padded to
  // `k_padded4` slots per token.
  if (int64_t{batch} * seq_len * k_padded4 > kMaxInt) {
    return absl::InvalidArgumentError(absl::StrCat(
        "SparseMoeGatedMlp padded pair count overflows int: batch=", batch,
        ", seq_len=", seq_len, ", num_experts_per_tok=", top_k));
  }
  LRT_TENSOR_RETURN_IF_ERROR(CheckGridProductFitsInt(
      "SparseMoeGatedMlp", "moe_up_swiglu x", (inter_slices + 3) / 4, 64));
  LRT_TENSOR_RETURN_IF_ERROR(CheckGridProductFitsInt(
      "SparseMoeGatedMlp", "moe_down_accum x", (d_slices + 3) / 4, 256));
  const ml_drift::GpuInfo& gpu_info = ctx.gpu_model_builder->gpu_info();
  // The kernels use 32- to 256-thread 1D workgroups.
  for (int wg : {32, 64, 128, 256}) {
    if (!ml_drift::IsValidWorkgroup(gpu_info, ml_drift::int3(wg, 1, 1))) {
      return absl::UnimplementedError(absl::StrCat(
          "SparseMoeGatedMlp requires workgroup size (", wg, ", 1, 1)"));
    }
  }

  const ml_drift::DataType float_type = input.tensor_desc.GetDataType();

  // Router gate is always uploaded as FP32 for exact top-k routing.
  LRT_TENSOR_ASSIGN_OR_RETURN(
      MoeConstantWeightHandles router_w,
      UploadMoeMatrixWeight(ctx, op.inputs[kRouterGateIdx], num_experts,
                            hidden_size, ml_drift::DataType::kFloat32));
  if (router_w.mode != MoeWeightMode::kFloat) {
    return absl::InvalidArgumentError(
        "SparseMoeGatedMlp router_gate must be a float weight tensor");
  }

  size_t next_input_idx = kNumBaseMoeInputs;
  std::optional<MlDriftTensorHandle> expert_bias_handle;
  if (data.has_expert_bias) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        expert_bias_handle, UploadMoeExpertVectorConstant(
                                ctx, op.inputs[next_input_idx++], num_experts,
                                /*pad_val=*/0.0f, "expert_bias", ":moe_bias"));
  }

  MlDriftTensorHandle router_input = input;
  if (data.has_separate_router_input) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        router_input, GetTensorHandle(ctx, op.inputs[next_input_idx++]));
    if (!HasHwcOrBhwcLayout(router_input.tensor_desc) ||
        router_input.tensor_desc.GetBHWCShape() != in_shape) {
      return absl::InvalidArgumentError(
          "SparseMoeGatedMlp router_input must have HWC/BHWC layout matching "
          "input shape");
    }
  }

  std::optional<MlDriftTensorHandle> per_expert_scale_handle;
  if (data.has_per_expert_scale) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        per_expert_scale_handle,
        UploadMoeExpertVectorConstant(
            ctx, op.inputs[next_input_idx++], num_experts, /*pad_val=*/1.0f,
            "per_expert_scale", ":moe_per_expert_scale"));
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(
      MoeConstantWeightHandles gate_exps,
      UploadMoeMatrixWeight(ctx, op.inputs[kGateExpsIdx],
                            num_experts * moe_inter, hidden_size, float_type));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      MoeConstantWeightHandles up_exps,
      UploadMoeMatrixWeight(ctx, op.inputs[kUpExpsIdx], num_experts * moe_inter,
                            hidden_size, float_type));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      MoeConstantWeightHandles down_exps,
      UploadMoeMatrixWeight(ctx, op.inputs[kDownExpsIdx],
                            num_experts * hidden_size, moe_inter, float_type));
  if (gate_exps.mode != up_exps.mode) {
    return absl::InvalidArgumentError(
        "SparseMoeGatedMlp gate_exps and up_exps must have matching weight "
        "quantization mode");
  }

  // Intermediate GPU tensors:
  //   selected_experts: BHWC(batch, 1, seq_len, k_padded4) DataType::kInt32
  //   selected_weights: BHWC(batch, 1, seq_len, k_padded4) DataType::kFloat32
  //   expert_hidden:    BHWC(batch, top_k, seq_len, moe_inter) float_type
  ml_drift::TensorDescriptor sel_idx_desc = CreateBhwcTensorDescriptor(
      ml_drift::DataType::kInt32, ml_drift::TensorStorageType::kBuffer,
      ml_drift::BHWC(batch, 1, seq_len, k_padded4));
  MlDriftTensorHandle sel_idx = ctx.gpu_model_builder->AddTensor(sel_idx_desc);

  ml_drift::TensorDescriptor sel_w_desc = CreateBhwcTensorDescriptor(
      ml_drift::DataType::kFloat32, ml_drift::TensorStorageType::kBuffer,
      ml_drift::BHWC(batch, 1, seq_len, k_padded4));
  MlDriftTensorHandle sel_w = ctx.gpu_model_builder->AddTensor(sel_w_desc);

  // A linear buffer: `top_k * moe_inter / 4` slices can exceed 2D texture
  // limits.
  ml_drift::TensorDescriptor exp_hidden_desc = CreateBhwcTensorDescriptor(
      float_type, ml_drift::TensorStorageType::kBuffer,
      ml_drift::BHWC(batch, top_k, seq_len, moe_inter));
  MlDriftTensorHandle exp_hidden =
      ctx.gpu_model_builder->AddTensor(exp_hidden_desc);

  // Note on relation to `litert/ml_drift/delegate/composite/moe_experts_kernel`
  // (`ml_drift::MakeConvWithBatchIds` / `MakeConvWithPackedGroups`):
  //   1. `CreateMoeExpertsFromNode` expects `top_weights` and `top_indices` as
  //      pre-computed inputs (no router GEMV, sigmoid/softmax scoring, or
  //      bias-assisted top-k) and hardcodes `MakeGeluTanh` on the gate branch,
  //      whereas `SparseMoeGatedMlpOperation` fuses the router + top-k stage
  //      and supports both SiLU (`SwiGLU`) and GeLU (`GeGLU`).
  //   2. `UploadMoeMatrixWeight` keeps the 3-D expert matrices in their compact
  //      linear `kBuffer` layout (`kInt4Block32` / `kInt8Block32` /
  //      `kInt8PerChannel` / `kFloat`) shared across passes via
  //      `SharedWeightsCache`, avoiding a 4-D `OHWI` `WeightsConversion` pass
  //      across all experts at compile time.
  // TODO(b/577601974): Move SparseMoeGatedMlp GPU lowering into a dedicated
  // `moe_ops_ml_drift.cc` translation unit and unify the expert projection
  // stages with `ml_drift::MakeConvWithBatchIds` / `MakeConvWithPackedGroups`.

  SparseMoeLowering m{
      .ctx = ctx,
      .data = data,
      .gpu_info = gpu_info,
      .float_type = float_type,
      .batch = batch,
      .seq_len = seq_len,
      .hidden_size = hidden_size,
      .moe_inter = moe_inter,
      .num_experts = num_experts,
      .top_k = top_k,
      .d_slices = d_slices,
      .inter_slices = inter_slices,
      .k_slices = k_slices,
      .k_padded4 = k_padded4,
      .input = input,
      .router_input = router_input,
      .out = out,
      .sel_idx = sel_idx,
      .sel_w = sel_w,
      .exp_hidden = exp_hidden,
      .router_w = router_w,
      .gate_exps = gate_exps,
      .up_exps = up_exps,
      .down_exps = down_exps,
      .expert_bias_handle = expert_bias_handle,
      .per_expert_scale_handle = per_expert_scale_handle,
      .parallel_router = num_experts % 4 == 0,
      .router_logits = std::nullopt,
  };
  if (m.parallel_router) {
    AddMoeRouterGemvOp(m);
  }

  // Long single-sequence passes (prefill) run the token-grouped expert kernels,
  // which read every expert row once per tile of pairs routed to that expert
  // instead of once per (token, slot). Symmetric `kFloat`, `kInt8PerChannel`,
  // and `kInt4Block32` are supported on all grouped paths; affine
  // `kInt4Block32` with zero points (e.g. GGUF Q4_K) is also supported on
  // Apple Metal 4 MPP.
  const GroupedMoeKernels grouped_kernels = SelectGroupedMoeKernels(
      gpu_info,
      gate_exps.mode == MoeWeightMode::kInt4Block32 &&
          up_exps.mode == MoeWeightMode::kInt4Block32,
      down_exps.mode == MoeWeightMode::kInt4Block32, hidden_size, moe_inter);
  const bool mpp_supports_zp = grouped_kernels.mpp;
  const bool tiled_int8_ok =
      UseTiledGroupedMoeInt8(gpu_info, grouped_kernels, gate_exps, up_exps,
                             down_exps, hidden_size, moe_inter);
  const auto grouped_mode_ok = [&](const MoeConstantWeightHandles& w) {
    return (w.mode != MoeWeightMode::kInt8Block32 || tiled_int8_ok) &&
           (!w.zero_point_handle.has_value() || mpp_supports_zp);
  };
  const bool use_grouped =
      batch == 1 && seq_len >= std::max(2, MoeGroupedMinTokens()) &&
      grouped_mode_ok(gate_exps) && grouped_mode_ok(up_exps) &&
      grouped_mode_ok(down_exps) &&
      MoeGroupChunk(hidden_size, MoeGroupInputs(gate_exps.mode)) > 0 &&
      MoeGroupChunk(moe_inter, MoeGroupInputs(down_exps.mode)) > 0;
  if (use_grouped) {
    AddMoeRouterTopKOp(m);
    AddGroupedMoeExperts(ctx, data, input, sel_idx, sel_w, exp_hidden,
                         gate_exps, up_exps, down_exps, out, seq_len,
                         num_experts, top_k, hidden_size, moe_inter);
    return CheckGpuOpOk(ctx, op);
  }

  // Small-batch speculative verify (`2 <= seq_len <= 8`, `num_pairs <= 64`):
  // deduplicate selected experts across tokens so each shared expert is read
  // and dequantized once across all tokens routed to it.
  const int up_dedup_buffers =
      6 + (gate_exps.scale_handle.has_value() ? 2 : 0) +
      (gate_exps.zero_point_handle.has_value() ? 1 : 0) +
      (up_exps.zero_point_handle.has_value() ? 1 : 0);
  const int down_dedup_buffers =
      5 + (down_exps.scale_handle.has_value() ? 1 : 0) +
      (down_exps.zero_point_handle.has_value() ? 1 : 0);
  const auto dedup_mode_ok = [](const MoeConstantWeightHandles& w) {
    return w.mode == MoeWeightMode::kInt4Block32 ||
           w.mode == MoeWeightMode::kInt8PerChannel ||
           w.mode == MoeWeightMode::kFloat;
  };
  const int64_t dedup_local_bytes =
      SupportsExactWave32Shuffle(gpu_info) ? 0 : int64_t{seq_len} * 64 * 2 * 16;
  const bool dedup_local_fits =
      !gpu_info.IsApiWebGpu() ||
      gpu_info.webgpu_info.max_compute_workgroup_storage_size <= 0 ||
      dedup_local_bytes <=
          gpu_info.webgpu_info.max_compute_workgroup_storage_size;
  if (batch == 1 && seq_len >= 2 && seq_len <= 8 && seq_len * top_k <= 64 &&
      MoeDedupSmallBatchEnabled() && dedup_mode_ok(gate_exps) &&
      dedup_mode_ok(up_exps) && dedup_mode_ok(down_exps) && dedup_local_fits &&
      !ExceedsWebGpuStorageBufferLimit(gpu_info, up_dedup_buffers) &&
      !ExceedsWebGpuStorageBufferLimit(gpu_info, down_dedup_buffers)) {
    AddMoeRouterTopKOp(m);
    const int num_pairs = seq_len * top_k;
    ml_drift::TensorDescriptor uniq_exp_desc =
        ml_drift::CreateHwcTensorDescriptor(
            ml_drift::DataType::kInt32, ml_drift::TensorStorageType::kBuffer,
            ml_drift::HWC(1, num_pairs, 4));
    MlDriftTensorHandle uniq_exp =
        ctx.gpu_model_builder->AddTensor(uniq_exp_desc);
    ml_drift::TensorDescriptor uniq_pairs_desc =
        ml_drift::CreateHwcTensorDescriptor(
            ml_drift::DataType::kInt32, ml_drift::TensorStorageType::kBuffer,
            ml_drift::HWC(num_pairs, seq_len > 4 ? 2 : 1, 4));
    MlDriftTensorHandle uniq_pairs =
        ctx.gpu_model_builder->AddTensor(uniq_pairs_desc);
    AddMoeDedupSmallBatchOp(m, uniq_exp, uniq_pairs);
    AddDecodeMoeUpDedupOp(m, uniq_exp, uniq_pairs);
    const MlDriftTensorHandle pair_out =
        AddDecodeMoeDownDedupOp(m, uniq_exp, uniq_pairs);
    AddMoeCombineOp(ctx, pair_out, sel_w, out, seq_len, top_k, hidden_size);
    return CheckGpuOpOk(ctx, op);
  }

  // On Apple Metal Wave32 decode / speculative verify (`W=1..5`), fuse
  // register-only Wave32 `moe_router_topk` directly into `moe_up_swiglu`
  // (zero atomics, zero TG mem, eliminating all `moe_router_topk` dispatches).
  const bool fuse_decode_topk = [&] {
    if (!m.parallel_router || !gpu_info.IsApiMetal() ||
        !SupportsExactWave32Shuffle(gpu_info) || num_experts > 256 ||
        top_k > 32) {
      return false;
    }
    const char* env = std::getenv("LRT_MOE_FUSE_DECODE_TOPK");
    return env == nullptr || absl::string_view(env) != "0";
  }();
  if (!fuse_decode_topk) {
    AddMoeRouterTopKOp(m);
  }
  // `moe_up_swiglu` binds x, sel_idx, gate_w, up_w, [gate_s, up_s],
  // [gate_zp], [up_zp], and out.
  // TODO(b/577601974): Split the zero points out instead of failing.
  const int up_buffers = 5 + (gate_exps.scale_handle.has_value() ? 2 : 0) +
                         (gate_exps.zero_point_handle.has_value() ? 1 : 0) +
                         (up_exps.zero_point_handle.has_value() ? 1 : 0);
  if (ExceedsWebGpuStorageBufferLimit(gpu_info, up_buffers)) {
    return absl::UnimplementedError(absl::StrCat(
        "SparseMoeGatedMlp: the decode gate / up expert kernel binds ",
        up_buffers,
        " storage buffers (zero points on both projections), more than this "
        "WebGPU device allows per shader stage"));
  }
  AddDecodeMoeUpOp(m, fuse_decode_topk);
  AddDecodeMoeDownOp(m);
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<PerLayerInputPrepOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  if (op.inputs.size() != 3) {
    return absl::InvalidArgumentError(
        absl::StrCat("PerLayerInputPrep on ML Drift expects 3 inputs, got ",
                     op.inputs.size()));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(const PerLayerInputPrepOperation& data,
                              op.As<PerLayerInputPrepOperation>());
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.size() != 1) {
    return absl::InvalidArgumentError(
        absl::StrCat("PerLayerInputPrep on ML Drift expects 1 output, got ",
                     outputs.size()));
  }
  if (data.num_layers <= 0 || data.hidden_size <= 0 || data.ple_dim <= 0 ||
      data.ple_dim % 4 != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Invalid PerLayerInputPrep parameters: num_layers=", data.num_layers,
        ", hidden_size=", data.hidden_size, ", ple_dim=", data.ple_dim));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(auto proj, GetTensorHandle(ctx, op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto ple_in, GetTensorHandle(ctx, op.inputs[1]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto norm_scale,
                              GetTensorHandle(ctx, op.inputs[2]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto out, GetTensorHandle(ctx, outputs[0]));

  const int ple_slices = data.ple_dim / 4;
  const ml_drift::BHWC out_shape = out.tensor_desc.GetBHWCShape();
  const ml_drift::BHWC proj_shape = proj.tensor_desc.GetBHWCShape();
  const ml_drift::BHWC ple_in_shape = ple_in.tensor_desc.GetBHWCShape();
  const ml_drift::BHWC norm_shape = norm_scale.tensor_desc.GetBHWCShape();
  const auto same_bhw = [&](const ml_drift::BHWC& s) {
    return s.b == out_shape.b && s.h == out_shape.h && s.w == out_shape.w;
  };
  if (!HasHwcOrBhwcLayout(proj.tensor_desc) ||
      !HasHwcOrBhwcLayout(ple_in.tensor_desc) ||
      !HasHwcOrBhwcLayout(norm_scale.tensor_desc) ||
      !HasHwcOrBhwcLayout(out.tensor_desc) || out_shape.b <= 0 ||
      out_shape.h <= 0 || out_shape.w <= 0 || out_shape.c <= 0 ||
      proj_shape.c <= 0 || ple_in_shape.c <= 0 || norm_shape.b != 1 ||
      norm_shape.h != 1 || norm_shape.w != 1 || norm_shape.c <= 0 ||
      !same_bhw(proj_shape) || !same_bhw(ple_in_shape)) {
    return absl::InvalidArgumentError(
        "PerLayerInputPrep on ML Drift: incompatible proj/ple_in/norm_scale/"
        "out shapes");
  }
  LRT_TENSOR_RETURN_IF_ERROR(CheckGridProductFitsInt(
      "PerLayerInputPrep", "x", out_shape.w, out_shape.h, out_shape.b));
  const int64_t needed_slices_64 =
      static_cast<int64_t>(data.num_layers) * ple_slices;
  if (needed_slices_64 > ml_drift::DivideRoundUp(out_shape.c, 4) ||
      needed_slices_64 > ml_drift::DivideRoundUp(proj_shape.c, 4) ||
      needed_slices_64 > ml_drift::DivideRoundUp(ple_in_shape.c, 4) ||
      ml_drift::DivideRoundUp(norm_shape.c, 4) < ple_slices) {
    return absl::InvalidArgumentError(
        "PerLayerInputPrep on ML Drift: incompatible proj/ple_in/norm_scale/"
        "out shapes");
  }
  const int width = out_shape.w * out_shape.h * out_shape.b;
  const ml_drift::GpuInfo& gpu_info = ctx.gpu_model_builder->gpu_info();
  const bool use_2d_coalesced = !proj.tensor_desc.IsCC4Layout() &&
                                !out.tensor_desc.IsCC4Layout() && width >= 16 &&
                                ple_slices >= 4;

  int wg_x = 1;
  int wg_z = 32;
  if (use_2d_coalesced) {
    const int max_total = gpu_info.GetMaxWorkGroupTotalSize() > 0
                              ? gpu_info.GetMaxWorkGroupTotalSize()
                              : 256;
    const int max_x = gpu_info.GetMaxWorkGroupSizeForX() > 0
                          ? gpu_info.GetMaxWorkGroupSizeForX()
                          : 256;
    const int max_z = gpu_info.GetMaxWorkGroupSizeForZ() > 0
                          ? gpu_info.GetMaxWorkGroupSizeForZ()
                          : 64;
    if (gpu_info.IsMali() || gpu_info.IsPowerVR() || gpu_info.IsApiMetal()) {
      wg_x = 16;
      wg_z = 4;
    } else {
      wg_x = width >= 32 ? 32 : 16;
      wg_z = 8;
    }
    wg_x = std::min(wg_x, max_x);
    wg_z = std::min({wg_z, max_z, ple_slices});
    while (wg_x * wg_z > max_total && wg_z > 1) wg_z /= 2;
    while (wg_x * wg_z > max_total && wg_x > 1) wg_x /= 2;
  }

  if (!ml_drift::IsValidWorkgroup(gpu_info, ml_drift::int3(wg_x, 1, wg_z))) {
    return absl::UnimplementedError(absl::StrCat(
        "PerLayerInputPrep requires workgroup size (", wg_x, ", 1, ", wg_z,
        ")"));
  }
  auto gpu_op = std::make_unique<FixedWorkgroupOp>(
      ::ml_drift::int3(width, data.num_layers, wg_z),
      ::ml_drift::int3(wg_x, 1, wg_z));
  gpu_op->AddSrcTensor("proj", proj.tensor_desc);
  gpu_op->AddSrcTensor("ple_in", ple_in.tensor_desc);
  gpu_op->AddSrcTensor("norm_scale", norm_scale.tensor_desc);
  gpu_op->AddDstTensor("out", out.tensor_desc);
  gpu_op->args_.AddInt("num_layers", data.num_layers);
  gpu_op->args_.AddInt("ple_slices", ple_slices);
  gpu_op->args_.AddFloat("inv_ple_dim",
                         1.0f / static_cast<float>(data.ple_dim));
  gpu_op->args_.AddFloat(
      "inv_sqrt_hidden",
      1.0f / std::sqrt(static_cast<float>(data.hidden_size)));
  gpu_op->args_.AddFloat("sqrt_ple_dim",
                         std::sqrt(static_cast<float>(data.ple_dim)));
  gpu_op->args_.AddFloat("inv_sqrt_2", 1.0f / std::sqrt(2.0f));
  gpu_op->args_.AddFloat("rms_norm_eps", data.rms_norm_eps);

  const std::string clamp_fp16 =
      out.tensor_desc.GetDataType() == ml_drift::DataType::kFloat16
          ? "res = clamp(res, ucl::Init<float4>(-65504.0f), "
            "ucl::Init<float4>(65504.0f));"
          : "";
  if (use_2d_coalesced) {
    std::string reduce_2d = "  float total_sq = shared_sq[tx][0]";
    for (int z = 1; z < wg_z; ++z) {
      absl::StrAppend(&reduce_2d, " + shared_sq[tx][", z, "]");
    }
    absl::StrAppend(&reduce_2d, ";\n");
    gpu_op->code_ = absl::StrReplaceAll(
        R"(
MAIN_FUNCTION($0) {
  __local float shared_sq[WG_X][WG_Z_STRIDE];
  int linear_xyb = ucl::GetGlobalId<0>();
  int hb = args.out.Height() * args.out.Batch();
  int X = linear_xyb / hb;
  int rem = linear_xyb % hb;
  int Y = rem / args.out.Batch();
  int B = rem % args.out.Batch();
  int L = ucl::GetGlobalId<1>();
  int tx = ucl::GetLocalId<0>();
  int tz = ucl::GetLocalId<2>();
  bool active =
      (X < args.out.Width() && Y < args.out.Height() && L < args.num_layers);
  int base_s = L * args.ple_slices;
  float sum_sq = 0.0f;
  if (active) {
    args.proj.SetBatchRef(B);
    args.ple_in.SetBatchRef(B);
    args.out.SetBatchRef(B);
    for (int s = tz; s < args.ple_slices; s += WG_Z) {
      float4 p = ucl::Convert<float4>(args.proj.Read(X, Y, base_s + s)) *
                 args.inv_sqrt_hidden;
      sum_sq += dot(p, p);
    }
  }
  shared_sq[tx][tz] = sum_sq;
  ucl::SyncThreads<WorkGroup, Local>();
  if (!active) {
    return;
  }
REDUCE_2D_CODE
  float inv_rms = rsqrt(total_sq * args.inv_ple_dim + args.rms_norm_eps);
  for (int s = tz; s < args.ple_slices; s += WG_Z) {
    float4 p = ucl::Convert<float4>(args.proj.Read(X, Y, base_s + s)) *
               args.inv_sqrt_hidden;
    float4 g = ucl::Convert<float4>(args.norm_scale.Read(0, 0, s));
    float4 p_norm = p * inv_rms * g;
    float4 tok = ucl::Convert<float4>(args.ple_in.Read(X, Y, base_s + s)) *
                 args.sqrt_ple_dim;
    float4 res = (p_norm + tok) * args.inv_sqrt_2;
    CLAMP_FP16
    {
      args.out::type lrt_wv = ucl::Convert<args.out::type>(res);
      args.out.Write(lrt_wv, X, Y, base_s + s);
    }
  }
}
)",
        {{"WG_X", absl::StrCat(wg_x)},
         {"WG_Z_STRIDE", absl::StrCat(wg_z + 1)},
         {"WG_Z", absl::StrCat(wg_z)},
         {"REDUCE_2D_CODE", reduce_2d},
         {"CLAMP_FP16", clamp_fp16}});
  } else {
    const bool is_apple_metal = SupportsAppleMetalSimdGroup(gpu_info);
    const std::string local_decl =
        is_apple_metal ? "" : "  __local float shared_sq[32];\n";
    const std::string reduce_sq_code =
        is_apple_metal ? "  float total_sq = simd_sum(sum_sq);\n"
                       : R"(  shared_sq[lane] = sum_sq;
  ucl::SyncThreads<WorkGroup, Local>();
  if (lane < 8) {
    shared_sq[lane] += shared_sq[lane + 8] + shared_sq[lane + 16] +
                       shared_sq[lane + 24];
  }
  ucl::SyncThreads<WorkGroup, Local>();
  float total_sq = shared_sq[0] + shared_sq[1] + shared_sq[2] + shared_sq[3] +
                   shared_sq[4] + shared_sq[5] + shared_sq[6] + shared_sq[7];
)";

    gpu_op->code_ = absl::StrReplaceAll(
        R"(
MAIN_FUNCTION($0) {
LOCAL_DECL  // A work group spans the lanes of one (X, Y, B, L) (`wg_x == 1`):
  // reading them from the group ids keeps the early return in uniform control
  // flow, which WGSL requires before barriers.
  int linear_xyb = ucl::GetGroupId<0>();
  int hb = args.out.Height() * args.out.Batch();
  int X = linear_xyb / hb;
  int rem = linear_xyb % hb;
  int Y = rem / args.out.Batch();
  int B = rem % args.out.Batch();
  int L = ucl::GetGroupId<1>();
  int lane = ucl::GetLocalId<2>();
  if (X >= args.out.Width() || Y >= args.out.Height() || L >= args.num_layers) {
    return;
  }
  args.proj.SetBatchRef(B);
  args.ple_in.SetBatchRef(B);
  args.norm_scale.SetBatchRef(0);
  args.out.SetBatchRef(B);
  int base_s = L * args.ple_slices;
  float sum_sq = 0.0f;
  for (int s = lane; s < args.ple_slices; s += 32) {
    float4 p = ucl::Convert<float4>(args.proj.Read(X, Y, base_s + s)) * args.inv_sqrt_hidden;
    sum_sq += dot(p, p);
  }
REDUCE_SQ_CODE  float inv_rms = rsqrt(total_sq * args.inv_ple_dim + args.rms_norm_eps);
  for (int s = lane; s < args.ple_slices; s += 32) {
    float4 p = ucl::Convert<float4>(args.proj.Read(X, Y, base_s + s)) * args.inv_sqrt_hidden;
    float4 g = ucl::Convert<float4>(args.norm_scale.Read(0, 0, s));
    float4 p_norm = p * inv_rms * g;
    float4 tok = ucl::Convert<float4>(args.ple_in.Read(X, Y, base_s + s)) * args.sqrt_ple_dim;
    float4 res = (p_norm + tok) * args.inv_sqrt_2;
    CLAMP_FP16
    { args.out::type lrt_wv = ucl::Convert<args.out::type>(res); args.out.Write(lrt_wv, X, Y, base_s + s); }
  }
}
)",
        {{"LOCAL_DECL", local_decl},
         {"REDUCE_SQ_CODE", reduce_sq_code},
         {"CLAMP_FP16", clamp_fp16}});
  }

  ctx.gpu_model_builder->AddGpuOperation({proj, ple_in, norm_scale}, {out},
                                         std::move(gpu_op),
                                         "per_layer_input_prep");
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<PleGateSliceMulOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  if (op.inputs.size() != 2) {
    return absl::InvalidArgumentError(
        absl::StrCat("PleGateSliceMul on ML Drift expects 2 inputs, got ",
                     op.inputs.size()));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(const PleGateSliceMulOperation& data,
                              op.As<PleGateSliceMulOperation>());
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.size() != 1) {
    return absl::InvalidArgumentError(absl::StrCat(
        "PleGateSliceMul on ML Drift expects 1 output, got ", outputs.size()));
  }
  if (data.layer_idx < 0 || data.ple_dim <= 0 || data.ple_dim % 4 != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Invalid PleGateSliceMul parameters: layer_idx=", data.layer_idx,
        ", ple_dim=", data.ple_dim));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(auto fc_gate, GetTensorHandle(ctx, op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto ple_all, GetTensorHandle(ctx, op.inputs[1]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto out, GetTensorHandle(ctx, outputs[0]));

  const ml_drift::BHWC out_shape = out.tensor_desc.GetBHWCShape();
  const ml_drift::BHWC gate_shape = fc_gate.tensor_desc.GetBHWCShape();
  const ml_drift::BHWC ple_shape = ple_all.tensor_desc.GetBHWCShape();
  const int64_t ple_slice_offset_64 =
      static_cast<int64_t>(data.layer_idx) * (data.ple_dim / 4);
  if (!HasHwcOrBhwcLayout(fc_gate.tensor_desc) ||
      !HasHwcOrBhwcLayout(ple_all.tensor_desc) ||
      !HasHwcOrBhwcLayout(out.tensor_desc) || gate_shape != out_shape ||
      ple_shape.b != 1 || out_shape.b != 1 || out_shape.h <= 0 ||
      out_shape.w <= 0 || out_shape.c <= 0 || ple_shape.c <= 0 ||
      ple_shape.h != out_shape.h || ple_shape.w != out_shape.w ||
      ple_slice_offset_64 > std::numeric_limits<int>::max() ||
      ple_slice_offset_64 + ml_drift::DivideRoundUp(out_shape.c, 4) >
          ml_drift::DivideRoundUp(ple_shape.c, 4)) {
    return absl::InvalidArgumentError(
        "PleGateSliceMul on ML Drift: incompatible fc_gate/ple_all/out shapes "
        "or layer slice out of range");
  }
  const int ple_slice_offset = static_cast<int>(ple_slice_offset_64);
  const auto& gpu_info = ctx.gpu_model_builder->gpu_info();
  const bool use_fast_exp_tanh =
      gpu_info.IsApiOpenCl() && (gpu_info.IsAdreno() || gpu_info.IsMali());
  const std::string tanh_expr =
      use_fast_exp_tanh ? R"(float4 exp2x = native_exp(2.0f * inner);
    float4 tanh_val = (exp2x - ucl::Init<float4>(1.0f)) / (exp2x + ucl::Init<float4>(1.0f));)"
                        : R"(float4 tanh_val = tanh(inner);)";
  const std::string clamp_fp16 =
      out.tensor_desc.GetDataType() == ml_drift::DataType::kFloat16
          ? "res = clamp(res, ucl::Init<float4>(-65504.0f), "
            "ucl::Init<float4>(65504.0f));"
          : "";

  // By passing `fc_gate` as `src_tensor_0` and reading `src_tensor_1`
  // (`ple_all`) directly at `S_COORD + args.ple_slice_offset` without
  // referencing `in2_value`, `CreateGpuOperation` sets `elementwise_ = true`
  // and `elementwise_inputs_ = 1`. `LinkNodes` then merges this operation
  // directly into the epilogue of `FullyConnected(hidden, ple_gate_w)` (`0`
  // extra kernel dispatches!).
  const std::string set_ple_batch =
      ple_all.tensor_desc.HasAxis(ml_drift::Axis::kBatch)
          ? "args.src_tensor_1.SetBatchRef(0);\n    "
          : "";
  ml_drift::ElementwiseDescriptor op_desc;
  op_desc.args.AddInt("ple_slice_offset", ple_slice_offset);
  op_desc.code = absl::StrReplaceAll(
      R"(
    float4 g_val = ucl::Convert<float4>(in_value);
    float4 g3_val = g_val * g_val * g_val;
    float4 inner = clamp(0.7978845608f * (g_val + 0.044715f * g3_val),
                         ucl::Init<float4>(-10.0f), ucl::Init<float4>(10.0f));
    TANH_EXPR
    SET_PLE_BATCHfloat4 u_val = ucl::Convert<float4>(args.src_tensor_1.Read(X_COORD, Y_COORD, S_COORD + args.ple_slice_offset));
    float4 res = 0.5f * g_val * (ucl::Init<float4>(1.0f) + tanh_val) * u_val;
    CLAMP_FP16
    out_value = ucl::Convert<OUT_TYPE>(res);
  )",
      {{"TANH_EXPR", tanh_expr},
       {"SET_PLE_BATCH", set_ple_batch},
       {"CLAMP_FP16", clamp_fp16},
       {"OUT_TYPE",
        ml_drift::ToUclDataType(out.tensor_desc.GetDataType(), 4)}});

  ml_drift::OperationDef definition;
  definition.src_tensors.push_back(fc_gate.tensor_desc);
  definition.src_tensors.push_back(ple_all.tensor_desc);
  definition.dst_tensors.push_back(out.tensor_desc);

  ctx.gpu_model_builder->AddGpuOperation(
      {fc_gate, ple_all}, {out},
      std::make_unique<ml_drift::GPUOperation>(
          ml_drift::CreateGpuOperation(definition, std::move(op_desc))),
      "ple_gate_slice_mul");
  return CheckGpuOpOk(ctx, op);
}

namespace {

std::optional<float> TryReadConstantFloatScalarForNorm(
    const MlDriftBuildContext& ctx, const graph::Tensor& tensor) {
  if (ctx.graph_tensor_to_handle.contains(tensor)) {
    return std::nullopt;
  }
  absl::StatusOr<const graph::TensorInformation&> info = graph::GetInfo(tensor);
  if (!info.ok()) return std::nullopt;
  if (info->buffer == nullptr || info->quantization != nullptr ||
      (!info->name.empty() && ctx.external_weight_names.contains(info->name)) ||
      info->GetSize() != 1) {
    return std::nullopt;
  }
  if (!info->buffer->As<OwningCpuBuffer>().ok() &&
      !info->buffer->As<SpanCpuBuffer>().ok()) {
    return std::nullopt;
  }
  auto locked = info->buffer->Lock();
  if (locked.data() == nullptr) return std::nullopt;
  if (info->type == Type::kFP32) {
    if (locked.size() < sizeof(float)) return std::nullopt;
    float val = 0.0f;
    std::memcpy(&val, locked.data(), sizeof(val));
    return val;
  }
  if (info->type == Type::kBF16) {
    if (locked.size() < sizeof(bf16_t)) return std::nullopt;
    bf16_t val{};
    std::memcpy(&val, locked.data(), sizeof(val));
    return Conversion<Type::kFP32, Type::kBF16>::Call(val);
  }
  if (info->type == Type::kFP16) {
    if (locked.size() < sizeof(fp16_t)) return std::nullopt;
    fp16_t val{};
    std::memcpy(&val, locked.data(), sizeof(val));
    return Conversion<Type::kFP32, Type::kFP16>::Call(val);
  }
  return std::nullopt;
}

std::string Emit1dWgZReduceCode(int wg_z, bool is_apple_metal,
                                absl::string_view in_var,
                                absl::string_view out_var,
                                absl::string_view shared_name) {
  if (is_apple_metal && wg_z == 32) {
    return absl::StrCat("  float ", out_var, " = simd_sum(", in_var, ");\n");
  }
  if (is_apple_metal && wg_z == 64) {
    return absl::StrCat(
        "  ", in_var, " = simd_sum(", in_var, ");\n",
        "  if ((lane & 31) == 0) { ", shared_name, "[lane >> 5] = ", in_var,
        "; }\n", "  ucl::SyncThreads<WorkGroup, Local>();\n", "  float ",
        out_var, " = ", shared_name, "[0] + ", shared_name, "[1];\n");
  }
  if (is_apple_metal && wg_z == 128) {
    return absl::StrCat("  ", in_var, " = simd_sum(", in_var, ");\n",
                        "  if ((lane & 31) == 0) { ", shared_name,
                        "[lane >> 5] = ", in_var, "; }\n",
                        "  ucl::SyncThreads<WorkGroup, Local>();\n", "  float ",
                        out_var, " = ", shared_name, "[0] + ", shared_name,
                        "[1] + ", shared_name, "[2] + ", shared_name, "[3];\n");
  }
  if (wg_z == 32) {
    return absl::StrCat(
        "  ", shared_name, "[lane] = ", in_var, ";\n",
        "  ucl::SyncThreads<WorkGroup, Local>();\n", "  if (lane < 8) { ",
        shared_name, "[lane] += ", shared_name, "[lane + 8] + ", shared_name,
        "[lane + 16] + ", shared_name, "[lane + 24]; }\n",
        "  ucl::SyncThreads<WorkGroup, Local>();\n", "  float ", out_var, " = ",
        shared_name, "[0] + ", shared_name, "[1] + ", shared_name, "[2] + ",
        shared_name, "[3] + ", shared_name, "[4] + ", shared_name, "[5] + ",
        shared_name, "[6] + ", shared_name, "[7];\n");
  }
  if (wg_z == 64) {
    return absl::StrCat(
        "  ", shared_name, "[lane] = ", in_var, ";\n",
        "  ucl::SyncThreads<WorkGroup, Local>();\n", "  if (lane < 8) { ",
        shared_name, "[lane] += ", shared_name, "[lane + 8] + ", shared_name,
        "[lane + 16] + ", shared_name, "[lane + 24] + ", shared_name,
        "[lane + 32] + ", shared_name, "[lane + 40] + ", shared_name,
        "[lane + 48] + ", shared_name, "[lane + 56]; }\n",
        "  ucl::SyncThreads<WorkGroup, Local>();\n", "  float ", out_var, " = ",
        shared_name, "[0] + ", shared_name, "[1] + ", shared_name, "[2] + ",
        shared_name, "[3] + ", shared_name, "[4] + ", shared_name, "[5] + ",
        shared_name, "[6] + ", shared_name, "[7];\n");
  }
  return absl::StrCat(
      "  ", shared_name, "[lane] = ", in_var, ";\n",
      "  ucl::SyncThreads<WorkGroup, Local>();\n", "  if (lane < 16) { ",
      shared_name, "[lane] += ", shared_name, "[lane + 16] + ", shared_name,
      "[lane + 32] + ", shared_name, "[lane + 48] + ", shared_name,
      "[lane + 64] + ", shared_name, "[lane + 80] + ", shared_name,
      "[lane + 96] + ", shared_name, "[lane + 112]; }\n",
      "  ucl::SyncThreads<WorkGroup, Local>();\n", "  if (lane < 4) { ",
      shared_name, "[lane] += ", shared_name, "[lane + 4] + ", shared_name,
      "[lane + 8] + ", shared_name, "[lane + 12]; }\n",
      "  ucl::SyncThreads<WorkGroup, Local>();\n", "  float ", out_var, " = ",
      shared_name, "[0] + ", shared_name, "[1] + ", shared_name, "[2] + ",
      shared_name, "[3];\n");
}

std::string Emit2dWgZReduceCode(int wg_z, absl::string_view in_var,
                                absl::string_view out_var,
                                absl::string_view shared_name) {
  std::string sum_expr;
  for (int i = 0; i < wg_z; ++i) {
    if (i > 0) absl::StrAppend(&sum_expr, " + ");
    absl::StrAppend(&sum_expr, shared_name, "[", i, "][lx]");
  }
  return absl::StrCat("  ", shared_name, "[lane][lx] = ", in_var, ";\n",
                      "  ucl::SyncThreads<WorkGroup, Local>();\n",
                      "  if (lane == 0) { ", shared_name,
                      "[0][lx] = ", sum_expr, "; }\n",
                      "  ucl::SyncThreads<WorkGroup, Local>();\n", "  float ",
                      out_var, " = ", shared_name, "[0][lx];\n");
}

}  // namespace

absl::Status
OpMixin<RmsNormResidualRmsNormOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(const RmsNormResidualRmsNormOperation& data,
                              op.As<RmsNormResidualRmsNormOperation>());
  const size_t min_inputs = data.has_norm2 ? 4 : 3;
  if (op.inputs.size() != min_inputs && op.inputs.size() != min_inputs + 1) {
    return absl::InvalidArgumentError(absl::StrCat(
        "RmsNormResidualRmsNorm on ML Drift expects ", min_inputs, " or ",
        min_inputs + 1, " inputs, got ", op.inputs.size()));
  }
  if (data.has_output_clamp &&
      !(data.output_clamp_min <= data.output_clamp_max)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "RmsNormResidualRmsNorm output clamp requires min <= max, got [",
        data.output_clamp_min, ", ", data.output_clamp_max, "]"));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  const size_t expected_outputs = data.emit_residual ? 2 : 1;
  if (outputs.size() != expected_outputs) {
    return absl::InvalidArgumentError(
        absl::StrCat("RmsNormResidualRmsNorm expected ", expected_outputs,
                     " outputs, got ", outputs.size()));
  }

  auto check_supported_tensor = [&](const graph::Tensor& t,
                                    bool check_constant_quant) -> absl::Status {
    LRT_TENSOR_ASSIGN_OR_RETURN(const auto& info, graph::GetInfo(t));
    if (BitSize(info.type) < 8 ||
        (check_constant_quant && info.buffer != nullptr &&
         info.quantization != nullptr)) {
      return absl::UnimplementedError(
          "RmsNormResidualRmsNorm doesn't support quantized constant or "
          "sub-byte inputs in ML Drift.");
    }
    return absl::OkStatus();
  };
  for (const graph::Tensor& t : op.inputs) {
    LRT_TENSOR_RETURN_IF_ERROR(
        check_supported_tensor(t, /*check_constant_quant=*/true));
  }
  for (const graph::Tensor& t : outputs) {
    LRT_TENSOR_RETURN_IF_ERROR(
        check_supported_tensor(t, /*check_constant_quant=*/false));
  }

  auto get_non_linear_handle =
      [&](const graph::Tensor& t,
          bool allow_constant) -> absl::StatusOr<MlDriftTensorHandle> {
    if (allow_constant) {
      absl::StatusOr<MlDriftTensorHandle> const_handle =
          GetConstantTensorHandleInTensorLayout(ctx, t);
      if (const_handle.ok()) {
        if (const_handle->tensor_desc.GetLayout() ==
            ml_drift::Layout::kLinear) {
          return absl::UnimplementedError(
              "RmsNormResidualRmsNorm doesn't support LINEAR layout.");
        }
        return *const_handle;
      }
      if (!absl::IsUnimplemented(const_handle.status())) {
        return const_handle.status();
      }
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(auto handle, GetTensorHandle(ctx, t));
    if (handle.tensor_desc.GetLayout() == ml_drift::Layout::kLinear) {
      return absl::UnimplementedError(
          "RmsNormResidualRmsNorm doesn't support LINEAR layout.");
    }
    return handle;
  };

  LRT_TENSOR_ASSIGN_OR_RETURN(auto x,
                              get_non_linear_handle(op.inputs[0], false));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto residual,
                              get_non_linear_handle(op.inputs[1], false));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto norm1_scale,
                              get_non_linear_handle(op.inputs[2], true));
  std::optional<MlDriftTensorHandle> norm2_scale;
  if (data.has_norm2) {
    LRT_TENSOR_ASSIGN_OR_RETURN(norm2_scale,
                                get_non_linear_handle(op.inputs[3], true));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(auto dst_normed,
                              get_non_linear_handle(outputs[0], false));
  std::optional<MlDriftTensorHandle> dst_residual;
  if (data.emit_residual) {
    LRT_TENSOR_ASSIGN_OR_RETURN(dst_residual,
                                get_non_linear_handle(outputs[1], false));
  }

  const ml_drift::BHWC in_shape = x.tensor_desc.GetBHWCShape();
  if (x.tensor_desc.HasAxis(ml_drift::Axis::kDepth) || in_shape.b <= 0 ||
      in_shape.h <= 0 || in_shape.w <= 0 || in_shape.c <= 0 ||
      in_shape.c % 4 != 0) {
    return absl::InvalidArgumentError(
        "RmsNormResidualRmsNorm requires positive non-depth BHWC tensor with "
        "channels % 4 == 0");
  }
  auto check_same_shape = [&](const MlDriftTensorHandle& h,
                              absl::string_view name) -> absl::Status {
    if (h.tensor_desc.HasAxis(ml_drift::Axis::kDepth) ||
        h.tensor_desc.GetBHWCShape() != in_shape) {
      return absl::InvalidArgumentError(absl::StrCat(
          "RmsNormResidualRmsNorm requires ", name, " to match x BHWC shape."));
    }
    return absl::OkStatus();
  };
  LRT_TENSOR_RETURN_IF_ERROR(check_same_shape(residual, "residual"));
  LRT_TENSOR_RETURN_IF_ERROR(check_same_shape(dst_normed, "dst_normed"));
  if (dst_residual.has_value()) {
    LRT_TENSOR_RETURN_IF_ERROR(check_same_shape(*dst_residual, "dst_residual"));
    // The kernel writes and FP16-clamps both outputs with `dst_normed`'s type.
    if (dst_residual->tensor_desc.GetDataType() !=
        dst_normed.tensor_desc.GetDataType()) {
      return absl::InvalidArgumentError(
          "RmsNormResidualRmsNorm requires dst_residual to have the data type "
          "of dst_normed.");
    }
  }
  auto check_scale_shape = [&](const MlDriftTensorHandle& s,
                               absl::string_view name) -> absl::Status {
    if (s.tensor_desc.HasAxis(ml_drift::Axis::kDepth)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "RmsNormResidualRmsNorm doesn't support depth axis on ", name));
    }
    const ml_drift::BHWC ss = s.tensor_desc.GetBHWCShape();
    if (ss.c != in_shape.c || (ss.b != 1 && ss.b != in_shape.b) ||
        (ss.h != 1 && ss.h != in_shape.h) ||
        (ss.w != 1 && ss.w != in_shape.w)) {
      return absl::UnimplementedError(absl::StrCat(
          "RmsNormResidualRmsNorm requires ", name,
          " channels == in_shape.c and broadcastable b/h/w dimensions."));
    }
    return absl::OkStatus();
  };
  LRT_TENSOR_RETURN_IF_ERROR(check_scale_shape(norm1_scale, "norm1_scale"));
  if (norm2_scale.has_value()) {
    LRT_TENSOR_RETURN_IF_ERROR(check_scale_shape(*norm2_scale, "norm2_scale"));
  }
  const int slices = in_shape.c / 4;
  LRT_TENSOR_RETURN_IF_ERROR(CheckGridProductFitsInt(
      "RmsNormResidualRmsNorm", "x", in_shape.w, in_shape.b));
  const int total_w = in_shape.w * in_shape.b;
  const ml_drift::GpuInfo& gpu_info = ctx.gpu_model_builder->gpu_info();
  // `simd_sum` needs Apple7+ and MSL 2.2; others use the `__local` reduction.
  const bool is_apple_metal = SupportsAppleMetalSimdGroup(gpu_info);
  const bool use_2d_coalesced = total_w >= 16 && !x.tensor_desc.IsCC4Layout();

  std::optional<float> const_res_scale;
  std::optional<MlDriftTensorHandle> dyn_res_scale;
  if (op.inputs.size() == min_inputs + 1) {
    const graph::Tensor& res_scale_t = op.inputs[min_inputs];
    LRT_TENSOR_ASSIGN_OR_RETURN(const auto& res_scale_info,
                                graph::GetInfo(res_scale_t));
    if (res_scale_info.GetSize() != 1) {
      return absl::UnimplementedError(
          "RmsNormResidualRmsNorm on ML Drift requires scalar residual_scale.");
    }
    const_res_scale = TryReadConstantFloatScalarForNorm(ctx, res_scale_t);
    if (!const_res_scale.has_value()) {
      LRT_TENSOR_ASSIGN_OR_RETURN(dyn_res_scale,
                                  get_non_linear_handle(res_scale_t, true));
      if (dyn_res_scale->tensor_desc.HasAxis(ml_drift::Axis::kDepth)) {
        return absl::UnimplementedError(
            "RmsNormResidualRmsNorm doesn't support depth axis on "
            "residual_scale.");
      }
    }
  }

  const int max_wg_x = gpu_info.GetMaxWorkGroupSizeForX();
  const int max_wg_z = gpu_info.GetMaxWorkGroupSizeForZ();
  const int max_wg_total = gpu_info.GetMaxWorkGroupTotalSize();
  int wg_x = 1;
  int wg_z = 32;
  ::ml_drift::int3 grid_size(total_w, in_shape.h, 32);
  if (use_2d_coalesced) {
    wg_x = gpu_info.IsMali() ? 16 : 32;
    wg_z = gpu_info.IsMali() ? 4 : 8;
    if (max_wg_x > 0) wg_x = std::min(wg_x, max_wg_x);
    if (max_wg_z > 0) wg_z = std::min(wg_z, max_wg_z);
    if (max_wg_total > 0) {
      while (wg_x * wg_z > max_wg_total && wg_z > 1) {
        wg_z = std::max(1, wg_z / 2);
      }
      if (wg_x * wg_z > max_wg_total) {
        wg_x = max_wg_total;
      }
    }
    if (wg_x <= 0 || wg_z <= 0 || (max_wg_x > 0 && wg_x > max_wg_x) ||
        (max_wg_z > 0 && wg_z > max_wg_z) ||
        (max_wg_total > 0 && wg_x * wg_z > max_wg_total)) {
      return absl::UnimplementedError(
          "RmsNormResidualRmsNorm 2-D workgroup exceeds device limits.");
    }
    const int64_t aligned_w = ((int64_t{total_w} + wg_x - 1) / wg_x) * wg_x;
    if (aligned_w > std::numeric_limits<int>::max()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "RmsNormResidualRmsNorm grid size x overflows int: align(", total_w,
          ", ", wg_x, ")"));
    }
    grid_size =
        ::ml_drift::int3(static_cast<int>(aligned_w), in_shape.h, wg_z);
  } else {
    int desired_wg_z = 32;
    if (slices > 1024 && slices <= 2048) {
      desired_wg_z = 128;
    } else if (slices > 256) {
      desired_wg_z = 64;
    }
    const int z_limit =
        std::min(max_wg_z > 0 ? max_wg_z : desired_wg_z,
                 max_wg_total > 0 ? max_wg_total : desired_wg_z);
    wg_z = 0;
    for (int candidate : {128, 64, 32}) {
      if (candidate <= desired_wg_z && candidate <= z_limit) {
        wg_z = candidate;
        break;
      }
    }
    if (wg_z == 0) {
      return absl::UnimplementedError(
          "RmsNormResidualRmsNorm 1-D workgroup minimum 32 exceeds device "
          "limits.");
    }
    grid_size = ::ml_drift::int3(total_w, in_shape.h, wg_z);
  }

  auto gpu_op = std::make_unique<FixedWorkgroupOp>(
      grid_size, ::ml_drift::int3(wg_x, 1, wg_z));
  std::vector<MlDriftTensorHandle> src_handles = {x, residual, norm1_scale};
  gpu_op->AddSrcTensor("src_x", x.tensor_desc);
  gpu_op->AddSrcTensor("src_res", residual.tensor_desc);
  gpu_op->AddSrcTensor("norm1_scale", norm1_scale.tensor_desc);
  if (norm2_scale.has_value()) {
    src_handles.push_back(*norm2_scale);
    gpu_op->AddSrcTensor("norm2_scale", norm2_scale->tensor_desc);
  }
  if (dyn_res_scale.has_value()) {
    src_handles.push_back(*dyn_res_scale);
    gpu_op->AddSrcTensor("res_scale", dyn_res_scale->tensor_desc);
  }
  std::vector<MlDriftTensorHandle> dst_handles = {dst_normed};
  gpu_op->AddDstTensor("dst_normed", dst_normed.tensor_desc);
  if (dst_residual.has_value()) {
    dst_handles.push_back(*dst_residual);
    gpu_op->AddDstTensor("dst_residual", dst_residual->tensor_desc);
  }
  gpu_op->args_.AddFloat("inv_c", 1.0f / static_cast<float>(in_shape.c));
  gpu_op->args_.AddFloat("epsilon", data.rms_norm_eps);
  if (const_res_scale.has_value() && *const_res_scale != 1.0f) {
    gpu_op->args_.AddFloat("res_scale_val", *const_res_scale);
  }
  if (data.has_output_clamp) {
    gpu_op->args_.AddFloat("clamp_min", data.output_clamp_min);
    gpu_op->args_.AddFloat("clamp_max", data.output_clamp_max);
  }

  const ml_drift::BHWC s1_shape = norm1_scale.tensor_desc.GetBHWCShape();
  const std::string s1_xy = absl::StrCat(s1_shape.w > 1 ? "X" : "0", ", ",
                                         s1_shape.h > 1 ? "Y" : "0");
  std::string s2_xy;
  if (norm2_scale.has_value()) {
    const ml_drift::BHWC s2_shape = norm2_scale->tensor_desc.GetBHWCShape();
    s2_xy = absl::StrCat(s2_shape.w > 1 ? "X" : "0", ", ",
                         s2_shape.h > 1 ? "Y" : "0");
  }
  std::string set_batch_code =
      "  args.src_x.SetBatchRef(B);\n"
      "  args.src_res.SetBatchRef(B);\n"
      "  args.dst_normed.SetBatchRef(B);\n";
  if (dst_residual.has_value()) {
    absl::StrAppend(&set_batch_code, "  args.dst_residual.SetBatchRef(B);\n");
  }
  // Every tensor with a batch axis (any `kBHWC` layout, even with batch 1)
  // needs a batch reference before 3-coordinate reads.
  if (norm1_scale.tensor_desc.HasAxis(ml_drift::Axis::kBatch)) {
    absl::StrAppend(&set_batch_code, "  args.norm1_scale.SetBatchRef(",
                    s1_shape.b > 1 ? "B" : "0", ");\n");
  }
  if (norm2_scale.has_value() &&
      norm2_scale->tensor_desc.HasAxis(ml_drift::Axis::kBatch)) {
    absl::StrAppend(&set_batch_code, "  args.norm2_scale.SetBatchRef(",
                    norm2_scale->tensor_desc.GetBHWCShape().b > 1 ? "B" : "0",
                    ");\n");
  }

  const bool is_fp16 =
      dst_normed.tensor_desc.GetDataType() == ml_drift::DataType::kFloat16;
  const std::string dst_vec_type =
      ml_drift::ToUclDataType(dst_normed.tensor_desc.GetDataType(), 4);
  std::string code;
  auto append_dst_normed_write = [&](absl::string_view indent,
                                     absl::string_view val_var,
                                     absl::string_view s_expr) {
    if (data.has_output_clamp) {
      absl::StrAppend(&code, indent, val_var, " = clamp(", val_var,
                      ", ucl::Init<float4>(args.clamp_min), "
                      "ucl::Init<float4>(args.clamp_max));\n");
    }
    if (is_fp16) {
      absl::StrAppend(&code, indent, val_var, " = clamp(", val_var,
                      ", ucl::Init<float4>(-65504.0f), "
                      "ucl::Init<float4>(65504.0f));\n");
    }
    absl::StrAppend(&code, indent,
                    "{ args.dst_normed::type lrt_wv = "
                    "ucl::Convert<args.dst_normed::type>(",
                    val_var, "); args.dst_normed.Write(lrt_wv, X, Y, ", s_expr,
                    "); }\n");
  };
  std::string res_scale_load;
  std::string res_scale_mul;
  if (dyn_res_scale.has_value()) {
    if (dyn_res_scale->tensor_desc.HasAxis(ml_drift::Axis::kBatch)) {
      res_scale_load = "  args.res_scale.SetBatchRef(0);\n";
    }
    absl::StrAppend(
        &res_scale_load,
        "  float res_scale = ucl::Convert<float4>(args.res_scale.Read(0, 0, "
        "0)).x;\n");
    res_scale_mul = " * res_scale";
  } else if (const_res_scale.has_value() && *const_res_scale != 1.0f) {
    res_scale_mul = " * args.res_scale_val";
  }

  if (gpu_info.IsApiOpenCl()) {
    absl::StrAppend(&code, "__attribute__((reqd_work_group_size(", wg_x,
                    ", 1, ", wg_z, ")))\n");
  }
  absl::StrAppend(&code, "MAIN_FUNCTION($0) {\n");

  if (use_2d_coalesced) {
    absl::StrAppend(&code, "  __local float shared_sq1[", wg_z, "][", wg_x,
                    "];\n");
    if (data.has_norm2) {
      absl::StrAppend(&code, "  __local float shared_sq2[", wg_z, "][", wg_x,
                      "];\n");
    }
    absl::StrAppend(
        &code, "  int linear_xb = ucl::GetGlobalId<0>();\n",
        "  int lx = ucl::GetLocalId<0>();\n",
        "  int Y = ucl::GetGlobalId<1>();\n",
        "  int lane = ucl::GetLocalId<2>();\n",
        "  int X = linear_xb / args.dst_normed.Batch();\n",
        "  int B = linear_xb % args.dst_normed.Batch();\n",
        "  bool in_bounds = (X < args.dst_normed.Width() && Y < "
        "args.dst_normed.Height());\n",
        res_scale_load, "  float sum_sq1 = 0.0f;\n", "  if (in_bounds) {\n",
        set_batch_code, "    for (int S = lane; S < ", slices, "; S += ", wg_z,
        ") {\n",
        "      float4 xv = ucl::Convert<float4>(args.src_x.Read(X, "
        "Y, S));\n",
        "      sum_sq1 += dot(xv, xv);\n", "    }\n", "  }\n",
        Emit2dWgZReduceCode(wg_z, "sum_sq1", "total_sq1", "shared_sq1"),
        "  float inv_rms1 = rsqrt(total_sq1 * args.inv_c + "
        "args.epsilon);\n");
    if (data.has_norm2) {
      absl::StrAppend(&code, "  float sum_sq2 = 0.0f;\n");
    }
    absl::StrAppend(
        &code, "  if (in_bounds) {\n", "    for (int S = lane; S < ", slices,
        "; S += ", wg_z, ") {\n",
        "      float4 xv = ucl::Convert<float4>(args.src_x.Read(X, "
        "Y, S));\n",
        "      float4 rv = "
        "ucl::Convert<float4>(args.src_res.Read(X, Y, S));\n",
        "      float4 g1 = "
        "ucl::Convert<float4>(args.norm1_scale.Read(",
        s1_xy, ", S));\n", "      float4 h = (xv * inv_rms1 * g1 + rv)",
        res_scale_mul, ";\n");
    if (is_fp16) {
      absl::StrAppend(&code,
                      "      h = clamp(h, ucl::Init<float4>(-65504.0f), "
                      "ucl::Init<float4>(65504.0f));\n",
                      "      ", dst_vec_type, " h_q = ucl::Convert<",
                      dst_vec_type, ">(h);\n");
      if (dst_residual.has_value()) {
        absl::StrAppend(&code,
                        "      args.dst_residual.Write(h_q, X, Y, S);\n");
      }
      absl::StrAppend(&code, "      h = ucl::Convert<float4>(h_q);\n");
    } else if (dst_residual.has_value()) {
      absl::StrAppend(&code,
                      "      { args.dst_residual::type lrt_rv = "
                      "ucl::Convert<args.dst_residual::type>(h); "
                      "args.dst_residual.Write(lrt_rv, X, Y, S); }\n");
    }
    if (data.has_norm2) {
      absl::StrAppend(
          &code, "      sum_sq2 += dot(h, h);\n", "    }\n", "  }\n",
          Emit2dWgZReduceCode(wg_z, "sum_sq2", "total_sq2", "shared_sq2"),
          "  float inv_rms2 = rsqrt(total_sq2 * args.inv_c + "
          "args.epsilon);\n",
          "  if (in_bounds) {\n", "    for (int S = lane; S < ", slices,
          "; S += ", wg_z, ") {\n",
          "      float4 xv = ucl::Convert<float4>(args.src_x.Read(X, "
          "Y, S));\n",
          "      float4 rv = "
          "ucl::Convert<float4>(args.src_res.Read(X, Y, S));\n",
          "      float4 g1 = "
          "ucl::Convert<float4>(args.norm1_scale.Read(",
          s1_xy, ", S));\n",
          "      float4 g2 = "
          "ucl::Convert<float4>(args.norm2_scale.Read(",
          s2_xy, ", S));\n", "      float4 h = (xv * inv_rms1 * g1 + rv)",
          res_scale_mul, ";\n");
      if (is_fp16) {
        absl::StrAppend(&code,
                        "      h = clamp(h, ucl::Init<float4>(-65504.0f), "
                        "ucl::Init<float4>(65504.0f));\n",
                        "      h = ucl::Convert<float4>(ucl::Convert<",
                        dst_vec_type, ">(h));\n");
      }
      absl::StrAppend(&code, "      float4 out2 = h * inv_rms2 * g2;\n");
      append_dst_normed_write("      ", "out2", "S");
      absl::StrAppend(&code, "    }\n", "  }\n", "}\n");
    } else {
      absl::StrAppend(&code, "      float4 out2 = h;\n");
      append_dst_normed_write("      ", "out2", "S");
      absl::StrAppend(&code, "    }\n", "  }\n", "}\n");
    }
  } else {
    const int spt = (slices + wg_z - 1) / wg_z;
    const bool keep_in_regs = spt <= 16;
    if (is_apple_metal && wg_z == 64) {
      absl::StrAppend(&code, "  __local float shared_sq1[2];\n");
      if (data.has_norm2) {
        absl::StrAppend(&code, "  __local float shared_sq2[2];\n");
      }
    } else if (is_apple_metal && wg_z == 128) {
      absl::StrAppend(&code, "  __local float shared_sq1[4];\n");
      if (data.has_norm2) {
        absl::StrAppend(&code, "  __local float shared_sq2[4];\n");
      }
    } else if (!is_apple_metal) {
      absl::StrAppend(&code, "  __local float shared_sq1[", wg_z, "];\n");
      if (data.has_norm2) {
        absl::StrAppend(&code, "  __local float shared_sq2[", wg_z, "];\n");
      }
    }
    // A work group spans the lanes of one (X, Y) (`wg_x == 1`): reading them
    // from the group ids keeps the early return in uniform control flow,
    // which WGSL requires before barriers.
    absl::StrAppend(&code, "  int linear_xb = ucl::GetGroupId<0>();\n",
                    "  int X = linear_xb / args.dst_normed.Batch();\n",
                    "  int B = linear_xb % args.dst_normed.Batch();\n",
                    "  int Y = ucl::GetGroupId<1>();\n",
                    "  int lane = ucl::GetLocalId<2>();\n",
                    "  if (X >= args.dst_normed.Width() || Y >= "
                    "args.dst_normed.Height()) {\n",
                    "    return;\n", "  }\n", set_batch_code, res_scale_load);
    if (keep_in_regs) {
      absl::StrAppend(&code, "  float sum_sq1 = 0.0f;\n");
      for (int i = 0; i < spt; ++i) {
        const int base = i * wg_z;
        const bool needs_guard = (base + wg_z > slices);
        absl::StrAppend(&code, "  float4 b", i,
                        " = ucl::Init<float4>(0.0f);\n");
        if (needs_guard) {
          absl::StrAppend(&code, "  if (lane + ", base, " < ", slices, ") {\n");
        }
        absl::StrAppend(&code, "    b", i,
                        " = ucl::Convert<float4>(args.src_x.Read(X, Y, lane + ",
                        base, "));\n", "    sum_sq1 += dot(b", i, ", b", i,
                        ");\n");
        if (needs_guard) absl::StrAppend(&code, "  }\n");
      }
      absl::StrAppend(
          &code,
          Emit1dWgZReduceCode(wg_z, is_apple_metal, "sum_sq1", "total_sq1",
                              "shared_sq1"),
          "  float inv_rms1 = rsqrt(total_sq1 * args.inv_c + args.epsilon);\n");
      if (data.has_norm2) {
        absl::StrAppend(&code, "  float sum_sq2 = 0.0f;\n");
      }
      for (int i = 0; i < spt; ++i) {
        const int base = i * wg_z;
        const bool needs_guard = (base + wg_z > slices);
        if (needs_guard) {
          absl::StrAppend(&code, "  if (lane + ", base, " < ", slices, ") {\n");
        } else {
          absl::StrAppend(&code, "  {\n");
        }
        absl::StrAppend(
            &code, "    int S = lane + ", base, ";\n",
            "    float4 rv = ucl::Convert<float4>(args.src_res.Read(X, Y, "
            "S));\n",
            "    float4 g1 = ucl::Convert<float4>(args.norm1_scale.Read(",
            s1_xy, ", S));\n", "    b", i, " = (b", i, " * inv_rms1 * g1 + rv)",
            res_scale_mul, ";\n");
        if (is_fp16) {
          absl::StrAppend(&code, "    b", i, " = clamp(b", i,
                          ", ucl::Init<float4>(-65504.0f), "
                          "ucl::Init<float4>(65504.0f));\n",
                          "    ", dst_vec_type, " h_q = ucl::Convert<",
                          dst_vec_type, ">(b", i, ");\n");
          if (dst_residual.has_value()) {
            absl::StrAppend(&code,
                            "    args.dst_residual.Write(h_q, X, Y, S);\n");
          }
          absl::StrAppend(&code, "    b", i, " = ucl::Convert<float4>(h_q);\n");
        } else if (dst_residual.has_value()) {
          absl::StrAppend(&code,
                          "    { args.dst_residual::type lrt_rv = "
                          "ucl::Convert<args.dst_residual::type>(b",
                          i,
                          "); args.dst_residual.Write(lrt_rv, X, Y, S); }\n");
        }
        if (data.has_norm2) {
          absl::StrAppend(&code, "    sum_sq2 += dot(b", i, ", b", i, ");\n",
                          "  }\n");
        } else {
          absl::StrAppend(&code, "    float4 out2 = b", i, ";\n");
          append_dst_normed_write("    ", "out2", "S");
          absl::StrAppend(&code, "  }\n");
        }
      }
      if (data.has_norm2) {
        absl::StrAppend(&code,
                        Emit1dWgZReduceCode(wg_z, is_apple_metal, "sum_sq2",
                                            "total_sq2", "shared_sq2"),
                        "  float inv_rms2 = rsqrt(total_sq2 * args.inv_c + "
                        "args.epsilon);\n");
        for (int i = 0; i < spt; ++i) {
          const int base = i * wg_z;
          const bool needs_guard = (base + wg_z > slices);
          if (needs_guard) {
            absl::StrAppend(&code, "  if (lane + ", base, " < ", slices,
                            ") {\n");
          } else {
            absl::StrAppend(&code, "  {\n");
          }
          absl::StrAppend(
              &code, "    int S = lane + ", base, ";\n",
              "    float4 g2 = ucl::Convert<float4>(args.norm2_scale.Read(",
              s2_xy, ", S));\n", "    float4 out2 = b", i,
              " * inv_rms2 * g2;\n");
          append_dst_normed_write("    ", "out2", "S");
          absl::StrAppend(&code, "  }\n");
        }
      }
      absl::StrAppend(&code, "}\n");
    } else {
      absl::StrAppend(
          &code, "  float sum_sq1 = 0.0f;\n", "  for (int S = lane; S < ",
          slices, "; S += ", wg_z, ") {\n",
          "    float4 xv = ucl::Convert<float4>(args.src_x.Read(X, Y, S));\n",
          "    sum_sq1 += dot(xv, xv);\n", "  }\n",
          Emit1dWgZReduceCode(wg_z, is_apple_metal, "sum_sq1", "total_sq1",
                              "shared_sq1"),
          "  float inv_rms1 = rsqrt(total_sq1 * args.inv_c + args.epsilon);\n");
      if (data.has_norm2) {
        absl::StrAppend(&code, "  float sum_sq2 = 0.0f;\n");
      }
      absl::StrAppend(
          &code, "  for (int S = lane; S < ", slices, "; S += ", wg_z, ") {\n",
          "    float4 xv = ucl::Convert<float4>(args.src_x.Read(X, Y, S));\n",
          "    float4 rv = ucl::Convert<float4>(args.src_res.Read(X, Y, S));\n",
          "    float4 g1 = ucl::Convert<float4>(args.norm1_scale.Read(", s1_xy,
          ", S));\n", "    float4 h = (xv * inv_rms1 * g1 + rv)", res_scale_mul,
          ";\n");
      if (is_fp16) {
        absl::StrAppend(&code,
                        "    h = clamp(h, ucl::Init<float4>(-65504.0f), "
                        "ucl::Init<float4>(65504.0f));\n",
                        "    ", dst_vec_type, " h_q = ucl::Convert<",
                        dst_vec_type, ">(h);\n");
        if (dst_residual.has_value()) {
          absl::StrAppend(&code,
                          "    args.dst_residual.Write(h_q, X, Y, S);\n");
        }
        absl::StrAppend(&code, "    h = ucl::Convert<float4>(h_q);\n");
      } else if (dst_residual.has_value()) {
        absl::StrAppend(&code,
                        "    { args.dst_residual::type lrt_rv = "
                        "ucl::Convert<args.dst_residual::type>(h); "
                        "args.dst_residual.Write(lrt_rv, X, Y, S); }\n");
      }
      if (data.has_norm2) {
        absl::StrAppend(
            &code, "    sum_sq2 += dot(h, h);\n", "  }\n",
            Emit1dWgZReduceCode(wg_z, is_apple_metal, "sum_sq2", "total_sq2",
                                "shared_sq2"),
            "  float inv_rms2 = rsqrt(total_sq2 * args.inv_c + "
            "args.epsilon);\n",
            "  for (int S = lane; S < ", slices, "; S += ", wg_z, ") {\n",
            "    float4 xv = ucl::Convert<float4>(args.src_x.Read(X, Y, S));\n",
            "    float4 rv = ucl::Convert<float4>(args.src_res.Read(X, Y, "
            "S));\n",
            "    float4 g1 = ucl::Convert<float4>(args.norm1_scale.Read(",
            s1_xy, ", S));\n",
            "    float4 g2 = ucl::Convert<float4>(args.norm2_scale.Read(",
            s2_xy, ", S));\n", "    float4 h = (xv * inv_rms1 * g1 + rv)",
            res_scale_mul, ";\n");
        if (is_fp16) {
          absl::StrAppend(&code,
                          "    h = clamp(h, ucl::Init<float4>(-65504.0f), "
                          "ucl::Init<float4>(65504.0f));\n",
                          "    h = ucl::Convert<float4>(ucl::Convert<",
                          dst_vec_type, ">(h));\n");
        }
        absl::StrAppend(&code, "    float4 out2 = h * inv_rms2 * g2;\n");
        append_dst_normed_write("    ", "out2", "S");
        absl::StrAppend(&code, "  }\n", "}\n");
      } else {
        absl::StrAppend(&code, "    float4 out2 = h;\n");
        append_dst_normed_write("    ", "out2", "S");
        absl::StrAppend(&code, "  }\n", "}\n");
      }
    }
  }

  gpu_op->code_ = std::move(code);
  ctx.gpu_model_builder->AddGpuOperation(
      src_handles, dst_handles, std::move(gpu_op),
      data.has_norm2 ? "rms_norm_residual_rms_norm" : "rms_norm_residual");
  return CheckGpuOpOk(ctx, op);
}

}  // namespace litert::tensor::graph
