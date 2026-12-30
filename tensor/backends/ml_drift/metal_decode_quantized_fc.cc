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

#include "tensor/backends/ml_drift/metal_decode_quantized_fc.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_replace.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/kernel_info.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/buffer_desc.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/tuning_type.h"  // from @ml_drift
#include "ml_drift/common/task/util.h"  // from @ml_drift
#include "ml_drift/common/task/weights_layout.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "ml_drift/common/util.h"  // from @ml_drift

namespace litert::tensor {
namespace {

int GetEnvInt(const char* name) {
  const char* value = std::getenv(name);
  int parsed = 0;
  if (value == nullptr || !absl::SimpleAtoi(value, &parsed)) return 0;
  return parsed;
}

bool MetalDecodeFcEnabled(const ml_drift::GpuInfo& gpu_info) {
  const char* env = std::getenv("LRT_METAL_DECODE_FC");
  if (env != nullptr && env[0] != '\0') {
    const absl::string_view sv(env);
    if (sv == "0" || sv == "false") return false;
    if (sv == "1" || sv == "true") return true;
  }
  return gpu_info.IsApple() && gpu_info.IsApiMetal();
}

// Maximum small-batch sequence length (`src_shape.w`) lowered through
// `MetalDecodeQuantizedFc`. Single-token decode (`w == 1`) uses the full
// multi-output / K-unrolled path; small-batch speculative verify (`2 <= w <=
// 5`, covering MTP K=1..3 and DFlash block-4/5) reads and unpacks each weight
// once and reuses it across all `w` tokens in registers.
int MaxSmallBatchTokens() {
  const int env_max = GetEnvInt("LRT_METAL_DECODE_FC_MAX_W");
  if (env_max >= 1 && env_max <= 5) return env_max;
  return 5;
}

std::string TokSuffix(int seq_len, int t) {
  return seq_len == 1 ? std::string() : absl::StrCat("_t", t);
}

int NextPowerOfTwo(int v) {
  int p = 1;
  while (p < v && p < 1024) p *= 2;
  return p;
}

bool IsApple9OrOlderBionic(const ml_drift::GpuInfo& gpu_info) {
  return gpu_info.IsApple() && gpu_info.apple_info.IsBionic() &&
         gpu_info.apple_info.IsFamilyOrLower(
             ml_drift::AppleInfo::Family::kApple9);
}

bool SupportsAppleMetalSimdGroup(const ml_drift::GpuInfo& gpu_info) {
  return gpu_info.IsApiMetal() && gpu_info.IsApple() &&
         !gpu_info.apple_info.IsFamilyOrLower(
             ml_drift::AppleInfo::Family::kApple6) &&
         gpu_info.metal_info.IsMslVersionEqualOrHigher(2, 2) &&
         (gpu_info.supported_wave_sizes.empty() ||
          gpu_info.IsWaveSizeEqualTo32());
}

// Selects how many adjacent output slices (`dst_s`) each thread computes.
// On desktop Apple M-series GPUs (`cu >= 16`), unit-stride dual-slice `kUint8`
// (`2 x uint4` = 32B/thread at `wg_x = 64`) halves activation loads and hits
// ~85-90% of DRAM peak on wide `lm_head` projections (`dst_slices >= 16K`),
// whereas `kUint4` stays at `outs = 1` to preserve high workgroup occupancy
// across all 32-40 cores. Sub-word INT2 (`uint` = 4B) widens to 2 or 4 slices
// on wide layers (`outs = 2` on A17 Pro / Apple9 and older mobile).
int SelectOutsPerThread(const ml_drift::GpuInfo& gpu_info,
                        ml_drift::DataType storage_type, int dst_slices,
                        int cu_count) {
  const int override_outs = GetEnvInt("LRT_METAL_DECODE_FC_OUTS");
  const int max_outs = storage_type == ml_drift::DataType::kUint2 ? 4 : 2;
  if (override_outs == 1 || override_outs == 2 || override_outs == 4) {
    const int clamped = std::min(override_outs, max_outs);
    if (dst_slices % clamped == 0) return clamped;
  }
  if (storage_type == ml_drift::DataType::kUint8) {
    if (gpu_info.IsApple() && gpu_info.IsApiMetal() && cu_count >= 16 &&
        dst_slices >= 1024 * 16 && dst_slices % 128 == 0) {
      return 2;
    }
    return 1;
  }
  if (storage_type != ml_drift::DataType::kUint2) return 1;
  if (!IsApple9OrOlderBionic(gpu_info) && dst_slices >= 1024 * 16 &&
      dst_slices % 4 == 0) {
    return 4;
  }
  if (dst_slices % 2 == 0 && dst_slices >= 2 * 32 * cu_count * 2) {
    return 2;
  }
  return 1;
}

// Selects explicit K-loop software-prefetch unrolling (`1`, `2`, or `4`) to
// increase memory-level parallelism on desktop Apple Metal GPUs (`cu >= 16`)
// without increasing register pressure on short-K or narrow-N projections.
int SelectKUnroll(const ml_drift::GpuInfo& gpu_info,
                  ml_drift::DataType storage_type, int dst_slices,
                  int max_y_size, int cu_count) {
  const int override_unroll = GetEnvInt("LRT_METAL_DECODE_FC_K_UNROLL");
  if (override_unroll == 1 || override_unroll == 2 || override_unroll == 4) {
    return override_unroll;
  }
  if (gpu_info.IsApple() && gpu_info.IsApiMetal() && cu_count >= 16 &&
      storage_type == ml_drift::DataType::kUint4) {
    if (dst_slices >= 1024 * 16) return 2;
    if (dst_slices >= 2048 && max_y_size >= 16) return 4;
    if (dst_slices >= 512 && max_y_size >= 64) return 2;
  }
  return 1;
}

// Unified Apple Metal workgroup sizing matching ML Drift's proven
// `task_size_per_cu` split-K occupancy curve (`wg_total = 256` on `cu >= 16`,
// `128` on `cu < 16`). On desktop Apple M-series GPUs (`cu >= 16`), balances
// full 128B cache-line coalescing (`wg_x = 16` on wide projections) against
// saturating all compute units (`>= NextPowerOfTwo(cu_count)` workgroups on
// medium/narrow projections), narrows `wg_x` down to `1` with zero-barrier
// Wave32 `simd_shuffle_xor` reduction when needed, and sizes wide `lm_head` to
// `(64|128, 1, 1)`.
ml_drift::int3 SelectWorkGroupSize(const ml_drift::GpuInfo& gpu_info,
                                   ml_drift::DataType storage_type,
                                   int dst_slices, int x_tasks, int max_y_size,
                                   int outs_per_thread, int num_tokens,
                                   bool use_wave32_red) {
  const int cu_count = std::max(1, gpu_info.GetComputeUnitsCount());
  const int max_wg_threads =
      outs_per_thread >= 4 ? 128 : (cu_count >= 16 ? 256 : 128);
  // Allow `wg_y` up to `NextPowerOfTwo(max_y_size)` so e.g. `src_groups = 48`
  // completes in 1 iteration (`wg_y = 64`) instead of 2 imbalanced iterations.
  // When single-token Wave32 shuffle reduction is active, `wg_y = 256` with
  // `wg_x = 1` still needs only 1 barrier and 8 `shared_red` elements.
  const int max_y_cap =
      (num_tokens == 1 && use_wave32_red) ? max_wg_threads : 128;
  const int max_y_pow2 = NextPowerOfTwo(std::max(1, max_y_size));
  const int y_limit =
      std::max(1, std::min({max_y_pow2, max_y_cap, max_wg_threads}));

  const int env_x = GetEnvInt("LRT_METAL_DECODE_FC_WG_X");
  const int env_y = GetEnvInt("LRT_METAL_DECODE_FC_WG_Y");
  if (env_x >= 1 && env_y >= 1 && env_x * env_y <= 256 &&
      (env_y & (env_y - 1)) == 0 && env_y <= y_limit) {
    return ml_drift::int3(env_x, env_y, 1);
  }

  // Very wide outputs (e.g. `lm_head`): zero-reduction `(64|128|256, 1, 1)`.
  if (dst_slices >= 1024 * 16) {
    if (gpu_info.IsApple() && gpu_info.IsApiMetal() && cu_count >= 16) {
      if (storage_type == ml_drift::DataType::kUint4 ||
          (storage_type == ml_drift::DataType::kUint8 &&
           outs_per_thread == 2)) {
        return ml_drift::int3(64, 1, 1);
      }
      if (storage_type == ml_drift::DataType::kUint8) {
        return ml_drift::int3(128, 1, 1);
      }
    }
    return ml_drift::int3(max_wg_threads, 1, 1);
  }

  // Desktop Apple Metal GPUs (`cu >= 16`): keep `wg_x = 16` (128B full cache
  // line for `kUint4`) when output width gives >= 3 workgroups/CU, otherwise
  // narrow `wg_x` so workgroup count stays >= `NextPowerOfTwo(cu_count)` to
  // saturate every GPU core with Wave32 SIMD-shuffle split-K reduction.
  if (gpu_info.IsApple() && gpu_info.IsApiMetal() && cu_count >= 16) {
    int wg_x = 1;
    if (x_tasks >= 16 * cu_count * 3) {
      wg_x = 16;
    } else {
      const int target_wgs = NextPowerOfTwo(cu_count);
      int candidate = 16;
      while (candidate > 4 && x_tasks < candidate * target_wgs) {
        candidate /= 2;
      }
      wg_x = candidate;
      while (wg_x > 1 && (wg_x > x_tasks ||
                          ml_drift::DivideRoundUp(x_tasks, wg_x) < cu_count)) {
        wg_x /= 2;
      }
    }
    const bool allow_tall_y =
        ml_drift::DivideRoundUp(x_tasks, std::max(wg_x, 4)) < cu_count;
    const int desktop_y_cap = allow_tall_y ? y_limit : std::min(y_limit, 64);
    int wg_y = std::min(desktop_y_cap, max_wg_threads / wg_x);
    while (wg_x * wg_y < 32 && wg_x * 2 <= x_tasks &&
           wg_x * 2 * wg_y <= max_wg_threads) {
      wg_x *= 2;
    }
    return ml_drift::int3(wg_x, wg_y, 1);
  }

  const double tasks_per_cu = static_cast<double>(x_tasks) / cu_count;
  const int effective_bits =
      ml_drift::SizeInBitsOf(storage_type) * outs_per_thread;
  const double mult = effective_bits <= 8 ? (16.0 / effective_bits) : 1.0;
  int wg_y = 1;
  if (tasks_per_cu <= 2.0 * mult) {
    wg_y = 128;
  } else if (tasks_per_cu <= 4.0 * mult) {
    wg_y = 64;
  } else if (tasks_per_cu <= 8.0 * mult) {
    wg_y = 32;
  } else if (tasks_per_cu <= 16.0 * mult) {
    wg_y = 16;
  } else if (tasks_per_cu <= 32.0 * mult) {
    wg_y = 8;
  } else if (tasks_per_cu <= 64.0 * mult) {
    wg_y = 4;
  } else if (tasks_per_cu <= 128.0 * mult) {
    wg_y = 2;
  }
  // On mobile Apple GPUs (`cu < 16`), keep `wg_x >= 16` (128B full cache line
  // for INT4/INT2 `uint2` loads) and single-barrier `wg_y <= 8` whenever we
  // still have >= `4 * cu_count` workgroups (`16` SIMD groups/CU).
  if (cu_count < 16 && wg_y > 8 && x_tasks >= 16 * 4 * cu_count) {
    wg_y = 8;
  }
  wg_y = std::min(wg_y, max_wg_threads);
  int wg_x = max_wg_threads / wg_y;
  if (wg_y > y_limit) {
    wg_y = y_limit;
    while (wg_x * 2 <= x_tasks && wg_x * wg_y * 2 <= max_wg_threads &&
           (wg_x * wg_y < 32 || x_tasks >= wg_x * 2 * cu_count)) {
      wg_x *= 2;
    }
  }
  while (wg_x > 1 && (wg_x > x_tasks ||
                      ml_drift::DivideRoundUp(x_tasks, wg_x) < cu_count)) {
    if (wg_y * 2 <= y_limit && wg_y * 2 <= max_wg_threads) {
      wg_x /= 2;
      wg_y *= 2;
    } else if (wg_x / 2 * wg_y >= 32) {
      // Narrow-N fallback when `wg_y` is already at `y_limit`: cut `wg_x` so
      // more compute units receive workgroups while keeping >= 1 full wave.
      wg_x /= 2;
    } else {
      break;
    }
  }
  return ml_drift::int3(wg_x, wg_y, 1);
}

// Selects intra-group split-K factor (`1`, `2`, or `4`) for blockwise weights
// whose group count (`src_groups`) is too small to fill a 256-thread workgroup
// or saturate all compute units (e.g. `Shared_down` `[2048, 512]` with
// `src_groups = 16`, `HC_mix_up` `[8192, 256]` with `src_groups = 8`, or
// coarse `k256` weights). Each sub-split processes `src_group_size /`
// `sub_splits` consecutive slices inside the same quantization group, reusing
// L1-cached group scales with zero extra DRAM traffic.
int SelectBlockwiseSubSplits(const ml_drift::GpuInfo& gpu_info,
                             ml_drift::DataType storage_type, int dst_slices,
                             int x_tasks, bool is_blockwise, int src_groups,
                             int src_group_size, int outs_per_thread,
                             int num_tokens, bool use_wave32_red) {
  if (!is_blockwise || src_group_size < 4) return 1;
  const int env_sub = GetEnvInt("LRT_METAL_DECODE_FC_SUBSPLITS");
  if (env_sub == 1 || env_sub == 2 || env_sub == 4) {
    if (src_group_size % env_sub == 0 && src_group_size / env_sub >= 2) {
      return env_sub;
    }
    return 1;
  }
  const int cu_count = std::max(1, gpu_info.GetComputeUnitsCount());
  if (cu_count < 16 || dst_slices >= 1024 * 16 || num_tokens > 1) return 1;
  const int max_wg_threads = outs_per_thread >= 4 ? 128 : 256;
  const ml_drift::int3 base_wg = SelectWorkGroupSize(
      gpu_info, storage_type, dst_slices, x_tasks, src_groups, outs_per_thread,
      num_tokens, use_wave32_red);
  const bool underfilled_wg = base_wg.x * base_wg.y < max_wg_threads;
  const bool underfilled_cu =
      ml_drift::DivideRoundUp(x_tasks, base_wg.x) < cu_count;
  // For INT4 (`uint2` = 8B/thread), `wg_x = 16` already spans a full 128B cache
  // line; inflating `wg_x` beyond 16 solely because `src_groups` is tiny (e.g.
  // `HC_mix_up` `src_groups = 8`) halves workgroup count across CUs.
  const bool overwide_int4_x =
      storage_type == ml_drift::DataType::kUint4 && base_wg.x > 16;
  if (!underfilled_wg && !underfilled_cu && !overwide_int4_x) return 1;
  for (int sub : {2, 4}) {
    if (src_group_size % sub != 0 || src_group_size / sub < 2) continue;
    const ml_drift::int3 cand = SelectWorkGroupSize(
        gpu_info, storage_type, dst_slices, x_tasks, src_groups * sub,
        outs_per_thread, num_tokens, use_wave32_red);
    if (cand.x * cand.y >= max_wg_threads &&
        ml_drift::DivideRoundUp(x_tasks, cand.x) >=
            std::min(cu_count, x_tasks) &&
        (!overwide_int4_x || cand.x <= 16)) {
      return sub;
    }
  }
  int best_sub = 1;
  int best_threads = base_wg.x * base_wg.y;
  int best_wgs = ml_drift::DivideRoundUp(x_tasks, base_wg.x);
  for (int sub : {2, 4}) {
    if (src_group_size % sub != 0 || src_group_size / sub < 2) continue;
    const ml_drift::int3 cand = SelectWorkGroupSize(
        gpu_info, storage_type, dst_slices, x_tasks, src_groups * sub,
        outs_per_thread, num_tokens, use_wave32_red);
    const int cand_threads = cand.x * cand.y;
    const int cand_wgs = ml_drift::DivideRoundUp(x_tasks, cand.x);
    if (cand_threads > best_threads ||
        (cand_threads == best_threads && cand_wgs > best_wgs)) {
      best_sub = sub;
      best_threads = cand_threads;
      best_wgs = cand_wgs;
    }
  }
  return best_sub;
}

// INT2 unpack mode:
// - `0` (default): FP-pipe `floor` without inner-loop `* 4.0f` (1 convert,
//   0 integer ops; exact 4x factor folded into hoisted output scale).
// - `1`: integer bit-mask + 4x `uchar4` converts (`LRT_METAL_DECODE_FC_INT2=1`
//   for A/B testing).
bool UseInt2BitmaskUnpack() {
  return GetEnvInt("LRT_METAL_DECODE_FC_INT2") == 1;
}

// Maximum K-slices accumulated in FP16 before flushing scale/bias into `r`.
// Bounding each chunk to 8 slices (32 ch) for INT4/INT8 and 32 slices (128 ch)
// for INT2 keeps peak unscaled sums <= `480 * |v|` (INT4), `384 * |v|` (INT2),
// and `256 * |v|` (INT8 with 1/16 prescale), preventing FP16 overflow and
// catastrophic cancellation at arbitrary `K` and large activation magnitudes.
int ChunkSlices(ml_drift::DataType storage_type) {
  return storage_type == ml_drift::DataType::kUint2 ? 32 : 8;
}

// Power-of-2 prescaling applied to `v` inside the K-loop when accumulating in
// FP16 so unscaled quantized sums stay well inside `half` range (max 65504)
// while preserving exact FP16 mantissa bits (exponent shift only).
int InputPrescaleShift(ml_drift::DataType src_dtype,
                       ml_drift::DataType storage_type) {
  if (src_dtype != ml_drift::DataType::kFloat16) return 0;
  // INT8 (`[-128, 127]` over 32 channels/chunk) uses 1/16 prescale so even
  // uniform `|v| = 100` stays at `25600 < 65504`; INT4 and INT2 are bounded
  // by chunk size (`<= 480 * |v|` / `<= 384 * |v|`) with zero prescaling.
  return storage_type == ml_drift::DataType::kUint8 ? 4 : 0;
}

// Emits UCL code that unpacks one packed weight vector `w_expr` (kUint2,
// kUint4, or kUint8) for output slot `out_idx` and accumulates FMA dot products
// across all `seq_len` input activation vectors (`vs` / `vs_t<t>`) into
// `<acc_prefix>[ev|od]<slot>` registers. For kUint4, even and odd nibbles
// accumulate into separate `Type2` registers so per-nibble scaling factors
// (`16` vs `1`) can be folded once after the inner loop.
void AppendUnpackAccumulate(ml_drift::DataType storage_type, bool int2_bitmask,
                            const std::string& w_expr, int out_idx,
                            int outs_per_thread, int seq_len,
                            const std::string& acc_prefix, std::string* code) {
  if (storage_type == ml_drift::DataType::kUint2) {
    if (int2_bitmask) {
      // Integer bit-mask path: each byte `i` of `uint w` stores 4 x 2-bit
      // weights `(o0, o1, o2, o3)` for input channel `i`. Accumulate each
      // channel immediately to keep live temporaries to 1 `half4`.
      absl::StrAppend(code, "      {\n", "        uint w_u = ", w_expr, ";\n");
      static constexpr const char* kComps[4] = {"x", "y", "z", "w"};
      static constexpr const char* kMaskExprs[4] = {
          "(w_u & 0x03030303u)", "((w_u >> 2u) & 0x03030303u)",
          "((w_u >> 4u) & 0x03030303u)", "((w_u >> 6u) & 0x03030303u)"};
      for (int c = 0; c < 4; ++c) {
        if (seq_len == 1) {
          absl::StrAppend(code, "        ", acc_prefix, out_idx, ".", kComps[c],
                          " += dot(vs, ucl::Convert<Type>("
                          "ucl::Reinterpret<uint, uchar4>(",
                          kMaskExprs[c], ")));\n");
        } else {
          absl::StrAppend(code, "        {\n",
                          "          Type wc = ucl::Convert<Type>("
                          "ucl::Reinterpret<uint, uchar4>(",
                          kMaskExprs[c], "));\n");
          for (int t = 0; t < seq_len; ++t) {
            const int slot = t * outs_per_thread + out_idx;
            absl::StrAppend(code, "          ", acc_prefix, slot, ".",
                            kComps[c], " += dot(vs", TokSuffix(seq_len, t),
                            ", wc);\n");
          }
          absl::StrAppend(code, "        }\n");
        }
      }
      absl::StrAppend(code, "      }\n");
    } else {
      // FP-pipe `floor` unpack with only 1 `uchar4` convert, 0 integer ops,
      // and NO `* 4.0f` inside the loop. Accumulating each output lane
      // immediately keeps only 2 `half4` temporaries (`t`, `f`) live.
      absl::StrAppend(code, "      {\n",
                      "        Type t = ucl::Convert<Type>("
                      "ucl::Reinterpret<uint, uchar4>(",
                      w_expr, ")) * ucl::Init<SType>(0.25f);\n",
                      "        Type f = floor(t);\n");
      if (seq_len == 1) {
        absl::StrAppend(
            code, "        ", acc_prefix, out_idx, ".x += dot(vs, t - f);\n",
            "        t = f * ucl::Init<SType>(0.25f);\n",
            "        f = floor(t);\n", "        ", acc_prefix, out_idx,
            ".y += dot(vs, t - f);\n",
            "        t = f * ucl::Init<SType>(0.25f);\n",
            "        f = floor(t);\n", "        ", acc_prefix, out_idx,
            ".z += dot(vs, t - f);\n", "        ", acc_prefix, out_idx,
            ".w += dot(vs, f);\n", "      }\n");
      } else {
        absl::StrAppend(code, "        Type w_c = t - f;\n");
        for (int t = 0; t < seq_len; ++t) {
          absl::StrAppend(code, "        ", acc_prefix,
                          t * outs_per_thread + out_idx, ".x += dot(vs",
                          TokSuffix(seq_len, t), ", w_c);\n");
        }
        absl::StrAppend(code, "        t = f * ucl::Init<SType>(0.25f);\n",
                        "        f = floor(t);\n", "        w_c = t - f;\n");
        for (int t = 0; t < seq_len; ++t) {
          absl::StrAppend(code, "        ", acc_prefix,
                          t * outs_per_thread + out_idx, ".y += dot(vs",
                          TokSuffix(seq_len, t), ", w_c);\n");
        }
        absl::StrAppend(code, "        t = f * ucl::Init<SType>(0.25f);\n",
                        "        f = floor(t);\n", "        w_c = t - f;\n");
        for (int t = 0; t < seq_len; ++t) {
          absl::StrAppend(code, "        ", acc_prefix,
                          t * outs_per_thread + out_idx, ".z += dot(vs",
                          TokSuffix(seq_len, t), ", w_c);\n");
        }
        for (int t = 0; t < seq_len; ++t) {
          absl::StrAppend(code, "        ", acc_prefix,
                          t * outs_per_thread + out_idx, ".w += dot(vs",
                          TokSuffix(seq_len, t), ", f);\n");
        }
        absl::StrAppend(code, "      }\n");
      }
    }
  } else if (storage_type == ml_drift::DataType::kUint4) {
    // Apple FP-pipe `floor` unpack with only 2 `uchar4` converts, 0 integer
    // ops, and NO `* 16.0f` inside the loop. Processing `w_p.x` before `w_p.y`
    // and accumulating sequentially keeps live temporaries to 3 `half4`s and
    // reuses unpacked `lo`/`hi` across all `seq_len` tokens in small-batch
    // verify.
    absl::StrAppend(
        code, "      {\n", "        uint2 w_p = ", w_expr, ";\n",
        "        Type wt = ucl::Convert<Type>("
        "ucl::Reinterpret<uint, uchar4>(w_p.x)) * ucl::Init<SType>(0.0625f);\n",
        "        Type hi = floor(wt);\n", "        Type lo = wt - hi;\n");
    for (int t = 0; t < seq_len; ++t) {
      const int slot = t * outs_per_thread + out_idx;
      const std::string vs = absl::StrCat("vs", TokSuffix(seq_len, t));
      absl::StrAppend(code, "        ", acc_prefix, "ev", slot, " += ", vs,
                      ".x * lo.xy;\n", "        ", acc_prefix, "ev", slot,
                      " += ", vs, ".y * lo.zw;\n", "        ", acc_prefix, "od",
                      slot, " += ", vs, ".x * hi.xy;\n", "        ", acc_prefix,
                      "od", slot, " += ", vs, ".y * hi.zw;\n");
    }
    absl::StrAppend(
        code,
        "        wt = ucl::Convert<Type>("
        "ucl::Reinterpret<uint, uchar4>(w_p.y)) * ucl::Init<SType>(0.0625f);\n",
        "        hi = floor(wt);\n", "        lo = wt - hi;\n");
    for (int t = 0; t < seq_len; ++t) {
      const int slot = t * outs_per_thread + out_idx;
      const std::string vs = absl::StrCat("vs", TokSuffix(seq_len, t));
      absl::StrAppend(code, "        ", acc_prefix, "ev", slot, " += ", vs,
                      ".z * lo.xy;\n", "        ", acc_prefix, "ev", slot,
                      " += ", vs, ".w * lo.zw;\n", "        ", acc_prefix, "od",
                      slot, " += ", vs, ".z * hi.xy;\n", "        ", acc_prefix,
                      "od", slot, " += ", vs, ".w * hi.zw;\n");
    }
    absl::StrAppend(code, "      }\n");
  } else {
    // `uint4 w`: XORing with `0x80808080u` converts stored unsigned `q + 128`
    // back to signed `char4` `q in [-128, 127]` in a single instruction,
    // making symmetric INT8 accumulation zero-mean and eliminating the bias
    // correction term altogether.
    absl::StrAppend(code, "      {\n", "        uint4 w_q = ", w_expr, ";\n");
    static constexpr const char* kComps[4] = {"x", "y", "z", "w"};
    for (int c = 0; c < 4; ++c) {
      if (seq_len == 1) {
        absl::StrAppend(code, "        ", acc_prefix, out_idx, " += vs.",
                        kComps[c],
                        " * ucl::Convert<Type>("
                        "ucl::Reinterpret<uint, char4>(w_q.",
                        kComps[c], " ^ 0x80808080u));\n");
      } else {
        absl::StrAppend(code, "        {\n",
                        "          Type wc = ucl::Convert<Type>("
                        "ucl::Reinterpret<uint, char4>(w_q.",
                        kComps[c], " ^ 0x80808080u));\n");
        for (int t = 0; t < seq_len; ++t) {
          const int slot = t * outs_per_thread + out_idx;
          absl::StrAppend(code, "          ", acc_prefix, slot, " += vs",
                          TokSuffix(seq_len, t), ".", kComps[c], " * wc;\n");
        }
        absl::StrAppend(code, "        }\n");
      }
    }
    absl::StrAppend(code, "      }\n");
  }
}

// Emits UCL code that folds raw integer-domain accumulators (`acc_prefix`) into
// floating-point output registers (`dst_r_prefix` via `assign_op`, e.g. "+="
// for blockwise groups or "=" for per-channel). Combines even/odd split
// nibbles, multiplies by per-block or per-channel scales (compensating for any
// input `prescale_shift`), applies range-shift and optional affine zero-point
// bias using `x_sum_name`, and updates all `outs_per_thread * seq_len` slots.
void AppendApplyScaleBias(ml_drift::DataType storage_type, bool int2_bitmask,
                          bool acc_r_in_fp32, int outs_per_thread, int seq_len,
                          bool split_group_outs, int prescale_shift,
                          bool is_blockwise, bool has_zero_point,
                          const std::string& acc_prefix,
                          const std::string& x_sum_name,
                          const std::string& dst_r_prefix,
                          const std::string& assign_op, std::string* code) {
  // INT8 (`^ 0x80808080u`) already removed its `128` storage offset during
  // unpack; INT4 and INT2 still hold unsigned `[0, 15]` / `[0, 3]` weights.
  const bool split_even_odd = storage_type == ml_drift::DataType::kUint4;
  const int range_shift =
      storage_type == ml_drift::DataType::kUint4
          ? 8
          : (storage_type == ml_drift::DataType::kUint2 ? 2 : 0);
  const bool needs_bias = range_shift != 0 || has_zero_point;
  const char* rescale_lit = prescale_shift == 4 ? "16.0f" : "4.0f";
  for (int u = 0; u < outs_per_thread; ++u) {
    const std::string dst_s_expr =
        u == 0 ? "base_dst_s"
               : (split_group_outs
                      ? absl::StrCat("(base_dst_s + ", u, " * WG_SIZE_X)")
                      : absl::StrCat("(base_dst_s + ", u, ")"));
    const std::string read_args =
        is_blockwise ? absl::StrCat(dst_s_expr, ", 0, g") : dst_s_expr;
    absl::StrAppend(code, "    {\n");
    absl::StrAppend(code,
                    "      RType ws = ucl::Convert<RType>("
                    "args.weights_scale.Read(",
                    read_args, "));\n");
    if (prescale_shift > 0) {
      absl::StrAppend(code, "      ws *= ucl::Init<RSType>(", rescale_lit,
                      ");\n");
    }
    std::string ws_acc_expr = "ws";
    if (storage_type == ml_drift::DataType::kUint4) {
      absl::StrAppend(
          code,
          "      RType ws_acc = ws * ucl::Init<RType>(16.0f, 1.0f, 16.0f, "
          "1.0f);\n");
      ws_acc_expr = "ws_acc";
    } else if (storage_type == ml_drift::DataType::kUint2 && !int2_bitmask) {
      absl::StrAppend(
          code,
          "      RType ws_acc = ws * ucl::Init<RType>(4.0f, 4.0f, 4.0f, "
          "1.0f);\n");
      ws_acc_expr = "ws_acc";
    }
    if (needs_bias) {
      if (has_zero_point) {
        absl::StrAppend(code,
                        "      RType wzp = ucl::Convert<RType>("
                        "args.weights_zero_point.Read(",
                        read_args, "));\n");
        if (range_shift != 0) {
          absl::StrAppend(code, "      RType wb = -ws * (ucl::Init<RType>(",
                          range_shift, ".0f) + wzp);\n");
        } else {
          absl::StrAppend(code, "      RType wb = -ws * wzp;\n");
        }
      } else {
        absl::StrAppend(code, "      RType wb = -ws * ucl::Init<RType>(",
                        range_shift, ".0f);\n");
      }
    }
    for (int t = 0; t < seq_len; ++t) {
      const int slot = t * outs_per_thread + u;
      const std::string raw_acc_vec =
          split_even_odd
              ? absl::StrCat("ucl::Init<Type>(", acc_prefix, "ev", slot, ".x, ",
                             acc_prefix, "od", slot, ".x, ", acc_prefix, "ev",
                             slot, ".y, ", acc_prefix, "od", slot, ".y)")
              : absl::StrCat(acc_prefix, slot);
      const std::string acc_vec =
          acc_r_in_fp32 ? absl::StrCat("ucl::Convert<RType>(", raw_acc_vec, ")")
                        : raw_acc_vec;
      if (!needs_bias) {
        absl::StrAppend(code, "      ", dst_r_prefix, slot, " ", assign_op, " ",
                        acc_vec, " * ", ws_acc_expr, ";\n");
      } else {
        const std::string xs_expr =
            acc_r_in_fp32 ? absl::StrCat("ucl::Convert<RSType>(", x_sum_name,
                                         TokSuffix(seq_len, t), ")")
                          : absl::StrCat(x_sum_name, TokSuffix(seq_len, t));
        absl::StrAppend(code, "      ", dst_r_prefix, slot, " ", assign_op, " ",
                        acc_vec, " * ", ws_acc_expr, " + ", xs_expr,
                        " * wb;\n");
      }
    }
    absl::StrAppend(code, "    }\n");
  }
}

// Returns the UCL output slice expression for output slot `u` of the current
// thread (`split_group_outs` interleaves slots across `WG_SIZE_X` threads).
std::string DstSliceExprFor(int u, bool split_group_outs) {
  if (u == 0) return "base_dst_s";
  if (split_group_outs) {
    return absl::StrCat("(base_dst_s + ", u, " * WG_SIZE_X)");
  }
  return absl::StrCat("(base_dst_s + ", u, ")");
}

// Returns the UCL vector type used to load one K-slice of packed weights for
// `storage_type` and `outs_per_thread`.
const char* WeightVecType(ml_drift::DataType storage_type,
                          int outs_per_thread) {
  if (storage_type == ml_drift::DataType::kUint2) {
    return outs_per_thread == 4 ? "uint4"
                                : (outs_per_thread == 2 ? "uint2" : "uint");
  }
  if (storage_type == ml_drift::DataType::kUint4) {
    return outs_per_thread == 2 ? "uint4" : "uint2";
  }
  return "uint4";
}

// Emits local accumulator variable declarations (`bacc*` or `acc*`) for one
// quantization block or per-channel chunk.
void AppendAccumulatorDecls(int num_accs, bool split_even_odd,
                            absl::string_view zero_val,
                            absl::string_view indent,
                            absl::string_view acc_prefix, std::string* code) {
  for (int slot = 0; slot < num_accs; ++slot) {
    if (split_even_odd) {
      absl::StrAppend(code, indent, "Type2 ", acc_prefix, "ev", slot,
                      " = ucl::Init<Type2>(", zero_val, ");\n");
      absl::StrAppend(code, indent, "Type2 ", acc_prefix, "od", slot,
                      " = ucl::Init<Type2>(", zero_val, ");\n");
    } else {
      absl::StrAppend(code, indent, "Type ", acc_prefix, slot,
                      " = ucl::Init<Type>(", zero_val, ");\n");
    }
  }
}

struct WeightStepConfig {
  ml_drift::DataType storage_type;
  bool int2_bitmask = false;
  int outs_per_thread = 1;
  int seq_len = 1;
  bool split_group_outs = false;
  int prescale_shift = 0;
  bool track_x_sum = false;
  bool sync_needs_uniform_tail = false;
  int wide_sync_mode = 0;
};

// Emits `unroll` back-to-back activation/weight loads followed by unpack and
// FMA accumulation steps to maximize memory-level parallelism before ALU work.
void AppendWeightSteps(const WeightStepConfig& cfg, int unroll,
                       absl::string_view acc_prefix,
                       absl::string_view x_sum_name,
                       absl::string_view src_s_base,
                       absl::string_view src_s_step, absl::string_view idx_base,
                       absl::string_view idx_step, std::string* code) {
  if (cfg.sync_needs_uniform_tail) {
    *code += "      if (base_task < args.x_tasks) {\n";
  }
  const char* wtype = WeightVecType(cfg.storage_type, cfg.outs_per_thread);
  // Phase 1: Issue all `unroll` activation + weight loads back-to-back to
  // maximize memory-level parallelism before unpacking.
  for (int uk = 0; uk < unroll; ++uk) {
    const std::string s_expr =
        uk == 0
            ? std::string(src_s_base)
            : absl::StrCat("(", src_s_base, " + ", uk, " * ", src_s_step, ")");
    const std::string i_expr =
        uk == 0 ? std::string(idx_base)
                : absl::StrCat("(", idx_base, " + ", uk, " * ", idx_step, ")");
    for (int t = 0; t < cfg.seq_len; ++t) {
      absl::StrAppend(code, "      Type v_", uk, TokSuffix(cfg.seq_len, t),
                      " = args.src_tensor.Read(", t, ", 0, ", s_expr,
                      ", 0);\n");
    }
    if (cfg.split_group_outs) {
      for (int u = 0; u < cfg.outs_per_thread; ++u) {
        const std::string u_idx =
            u == 0 ? i_expr
                   : absl::StrCat("(", i_expr, " + ", u, " * WG_SIZE_X)");
        absl::StrAppend(code, "      ", wtype, " w_", uk, "_", u,
                        " = args.weights.Read(", u_idx, ");\n");
      }
    } else {
      absl::StrAppend(code, "      ", wtype, " w_", uk, " = args.weights.Read(",
                      i_expr, ");\n");
    }
  }
  // Phase 2: Unpack & accumulate.
  for (int uk = 0; uk < unroll; ++uk) {
    *code += "      {\n";
    for (int t = 0; t < cfg.seq_len; ++t) {
      const std::string tsuf = TokSuffix(cfg.seq_len, t);
      if (cfg.prescale_shift > 0) {
        const char* inv_lit = cfg.prescale_shift == 4 ? "0.0625f" : "0.25f";
        absl::StrAppend(code, "        Type vs", tsuf, " = v_", uk, tsuf,
                        " * ucl::Init<SType>(", inv_lit, ");\n");
      } else {
        absl::StrAppend(code, "        Type vs", tsuf, " = v_", uk, tsuf,
                        ";\n");
      }
      if (cfg.track_x_sum) {
        absl::StrAppend(code, "        ", x_sum_name, tsuf, " += (vs", tsuf,
                        ".x + vs", tsuf, ".y) + (vs", tsuf, ".z + vs", tsuf,
                        ".w);\n");
      }
    }
    const std::string wname = absl::StrCat("w_", uk);
    if (cfg.storage_type == ml_drift::DataType::kUint2) {
      if (cfg.outs_per_thread == 4) {
        AppendUnpackAccumulate(cfg.storage_type, cfg.int2_bitmask, wname + ".x",
                               0, cfg.outs_per_thread, cfg.seq_len,
                               std::string(acc_prefix), code);
        AppendUnpackAccumulate(cfg.storage_type, cfg.int2_bitmask, wname + ".y",
                               1, cfg.outs_per_thread, cfg.seq_len,
                               std::string(acc_prefix), code);
        AppendUnpackAccumulate(cfg.storage_type, cfg.int2_bitmask, wname + ".z",
                               2, cfg.outs_per_thread, cfg.seq_len,
                               std::string(acc_prefix), code);
        AppendUnpackAccumulate(cfg.storage_type, cfg.int2_bitmask, wname + ".w",
                               3, cfg.outs_per_thread, cfg.seq_len,
                               std::string(acc_prefix), code);
      } else if (cfg.outs_per_thread == 2) {
        AppendUnpackAccumulate(cfg.storage_type, cfg.int2_bitmask, wname + ".x",
                               0, cfg.outs_per_thread, cfg.seq_len,
                               std::string(acc_prefix), code);
        AppendUnpackAccumulate(cfg.storage_type, cfg.int2_bitmask, wname + ".y",
                               1, cfg.outs_per_thread, cfg.seq_len,
                               std::string(acc_prefix), code);
      } else {
        AppendUnpackAccumulate(cfg.storage_type, cfg.int2_bitmask, wname, 0,
                               cfg.outs_per_thread, cfg.seq_len,
                               std::string(acc_prefix), code);
      }
    } else if (cfg.storage_type == ml_drift::DataType::kUint4) {
      if (cfg.outs_per_thread == 2) {
        AppendUnpackAccumulate(cfg.storage_type, cfg.int2_bitmask,
                               wname + ".xy", 0, cfg.outs_per_thread,
                               cfg.seq_len, std::string(acc_prefix), code);
        AppendUnpackAccumulate(cfg.storage_type, cfg.int2_bitmask,
                               wname + ".zw", 1, cfg.outs_per_thread,
                               cfg.seq_len, std::string(acc_prefix), code);
      } else {
        AppendUnpackAccumulate(cfg.storage_type, cfg.int2_bitmask, wname, 0,
                               cfg.outs_per_thread, cfg.seq_len,
                               std::string(acc_prefix), code);
      }
    } else if (cfg.split_group_outs) {
      for (int u = 0; u < cfg.outs_per_thread; ++u) {
        AppendUnpackAccumulate(
            cfg.storage_type, cfg.int2_bitmask, absl::StrCat(wname, "_", u), u,
            cfg.outs_per_thread, cfg.seq_len, std::string(acc_prefix), code);
      }
    } else {
      AppendUnpackAccumulate(cfg.storage_type, cfg.int2_bitmask, wname, 0,
                             cfg.outs_per_thread, cfg.seq_len,
                             std::string(acc_prefix), code);
    }
    *code += "      }\n";
  }
  if (cfg.sync_needs_uniform_tail) {
    *code += "      }\n";
  }
  if (cfg.wide_sync_mode == 2) {
    *code += "      ucl::SyncThreads<WorkGroup, None>();\n";
  }
}

class MetalDecodeQuantizedFc : public ml_drift::GPUOperation {
 public:
  MetalDecodeQuantizedFc() = default;
  MetalDecodeQuantizedFc(MetalDecodeQuantizedFc&&) = default;
  MetalDecodeQuantizedFc& operator=(MetalDecodeQuantizedFc&&) = default;
  MetalDecodeQuantizedFc(const MetalDecodeQuantizedFc&) = delete;
  MetalDecodeQuantizedFc& operator=(const MetalDecodeQuantizedFc&) = delete;

  std::vector<ml_drift::int3> GetPossibleKernelWorkGroups(
      ml_drift::TuningType tuning_type, const ml_drift::GpuInfo& gpu_info,
      const ml_drift::KernelInfo& kernel_info) const override {
    return {work_group_size_};
  }

  ml_drift::int3 GetGridSize() const override {
    return ml_drift::int3(x_tasks_, work_group_size_.y, 1);
  }

  static std::unique_ptr<MetalDecodeQuantizedFc> Create(
      const ml_drift::GpuInfo& gpu_info, const ml_drift::TensorDescriptor& src,
      const ml_drift::TensorDescriptor& dst,
      const ml_drift::GpuModelBuilder::Weights& weights,
      const ml_drift::TensorDescriptor& scale_desc,
      const ml_drift::TensorDescriptor* zero_point_desc,
      const ml_drift::TensorDescriptor* bias) {
    auto op = std::make_unique<MetalDecodeQuantizedFc>();
    const ml_drift::DataType storage_type = weights.desc.type;
    const int dst_slices = ml_drift::DivideRoundUp(weights.shape.o, 4);
    const int src_slices = ml_drift::DivideRoundUp(weights.shape.i, 4);
    const bool is_blockwise = weights.scale_zp_shape.i > 1;
    const int src_group_size =
        is_blockwise ? src_slices / weights.scale_zp_shape.i : src_slices;
    const bool has_zero_point = zero_point_desc != nullptr;
    const bool has_bias = bias != nullptr;
    const int seq_len = src.GetBHWCShape().w;
    const int cu_count = std::max(1, gpu_info.GetComputeUnitsCount());
    // For small-batch verify (`seq_len > 1`), `kUint8` wide `lm_head` keeps
    // `outs = 2` up to `seq_len <= 4` (`<= 8` accumulators fit cleanly in
    // registers for unit-stride 32B/thread coalescing), while `kUint4`/`kUint2`
    // dedicate registers to the `seq_len` token accumulators (`outs = 1`).
    int outs_per_thread =
        (seq_len == 1 ||
         (storage_type == ml_drift::DataType::kUint8 && seq_len <= 4))
            ? SelectOutsPerThread(gpu_info, storage_type, dst_slices, cu_count)
            : 1;
    const bool use_wave32_red_cand =
        !gpu_info.metal_info.is_simulator &&
        SupportsAppleMetalSimdGroup(gpu_info) &&
        GetEnvInt("LRT_METAL_DECODE_FC_NO_WAVE_RED") == 0;
    const int x_tasks_init = dst_slices / outs_per_thread;
    const int blockwise_sub_splits = SelectBlockwiseSubSplits(
        gpu_info, storage_type, dst_slices, x_tasks_init, is_blockwise,
        weights.scale_zp_shape.i, src_group_size, outs_per_thread, seq_len,
        use_wave32_red_cand);
    const int max_y_size = is_blockwise
                               ? weights.scale_zp_shape.i * blockwise_sub_splits
                               : src_slices;

    ml_drift::int3 wg = SelectWorkGroupSize(
        gpu_info, storage_type, dst_slices, x_tasks_init, max_y_size,
        outs_per_thread, seq_len, use_wave32_red_cand);
    // `kUint8` dual-output uses unit-stride `base_dst_s` and
    // `base_dst_s + WG_SIZE_X` within each workgroup, requiring
    // `dst_slices % (2 * wg.x) == 0`; fall back to `outs = 1` otherwise.
    if (storage_type == ml_drift::DataType::kUint8 && outs_per_thread > 1 &&
        dst_slices % (outs_per_thread * wg.x) != 0) {
      outs_per_thread = 1;
      wg = SelectWorkGroupSize(gpu_info, storage_type, dst_slices, dst_slices,
                               max_y_size, outs_per_thread, seq_len,
                               use_wave32_red_cand);
    }
    const int x_tasks = dst_slices / outs_per_thread;
    const bool split_group_outs =
        storage_type == ml_drift::DataType::kUint8 && outs_per_thread > 1;
    const int k_unroll = seq_len > 1
                             ? 1
                             : SelectKUnroll(gpu_info, storage_type, dst_slices,
                                             max_y_size, cu_count);

    op->x_tasks_ = x_tasks;
    op->work_group_size_ = wg;

    // Wide `lm_head` lockstep sync: controllable via
    // `LRT_METAL_DECODE_FC_WIDE_SYNC=0|1|2` (0=off, 1=chunk, 2=slice).
    // On Apple10+ desktop GPUs, 2-SIMD-group `(64, 1)` benefits from per-step
    // lockstep (`sync = 2`), while wider `(128|256, 1)` runs faster unsynced.
    int wide_sync_mode = 0;
    if (gpu_info.IsApple() && gpu_info.IsApiMetal() &&
        (gpu_info.apple_info.IsMSeries() || IsApple9OrOlderBionic(gpu_info)) &&
        dst_slices >= 1024 * 16 && op->work_group_size_.y == 1) {
      wide_sync_mode = (gpu_info.apple_info.gpu_family >=
                            ml_drift::AppleInfo::Family::kApple10 &&
                        op->work_group_size_.x > 64)
                           ? 0
                           : 2;
      if (const char* env = std::getenv("LRT_METAL_DECODE_FC_WIDE_SYNC");
          env != nullptr && env[0] != '\0') {
        int parsed = 0;
        if (absl::SimpleAtoi(env, &parsed) && parsed >= 0 && parsed <= 2) {
          wide_sync_mode = parsed;
        }
      }
      // Single-SIMD-group WGs (`wg.x <= 32`) execute in hardware lockstep and
      // never need a workgroup barrier.
      if (op->work_group_size_.x <= 32) {
        wide_sync_mode = 0;
      }
    }
    const bool use_wave32_red =
        !gpu_info.metal_info.is_simulator &&
        SupportsAppleMetalSimdGroup(gpu_info) &&
        GetEnvInt("LRT_METAL_DECODE_FC_NO_WAVE_RED") == 0 &&
        op->work_group_size_.y > 1 && op->work_group_size_.x <= 16 &&
        (op->work_group_size_.x & (op->work_group_size_.x - 1)) == 0 &&
        (op->work_group_size_.y & (op->work_group_size_.y - 1)) == 0 &&
        (op->work_group_size_.x * op->work_group_size_.y) >= 32 &&
        (op->work_group_size_.x * op->work_group_size_.y) % 32 == 0;

    op->AddSrcTensor("src_tensor", src);
    op->AddDstTensor("dst_tensor", dst);
    op->args_.AddInt("x_tasks", x_tasks);
    if (split_group_outs) {
      op->args_.AddInt("dst_slices", dst_slices);
    }
    if (is_blockwise) {
      op->args_.AddInt("src_groups", weights.scale_zp_shape.i);
    }

    ml_drift::BufferDescriptor w_buf;
    w_buf.element_type = ml_drift::DataType::kUint32;
    if (storage_type == ml_drift::DataType::kUint2) {
      w_buf.element_size = outs_per_thread;
    } else if (storage_type == ml_drift::DataType::kUint4) {
      w_buf.element_size = 2 * outs_per_thread;
    } else {
      w_buf.element_size = 4;
    }
    op->AddSrcBuffer("weights", w_buf);
    op->AddSrcTensor("weights_scale", scale_desc);
    if (zero_point_desc != nullptr) {
      op->AddSrcTensor("weights_zero_point", *zero_point_desc);
    }
    if (has_bias) {
      op->AddSrcTensor("biases", *bias);
    }

    const bool scale_is_fp32 =
        scale_desc.GetDataType() == ml_drift::DataType::kFloat32;
    const bool zero_point_is_fp32 =
        zero_point_desc != nullptr &&
        zero_point_desc->GetDataType() == ml_drift::DataType::kFloat32;
    // Keep outer accumulator in FP32 whenever FP16 inputs meet FP32-promoted
    // scales or zero points so FP16-subnormal scales never underflow and
    // FP32-promoted zero points never overflow in `half4` (including `kUint8`
    // layers whose scales can fall below 2^-18 even after the 16x prescale).
    const bool acc_r_in_fp32 =
        (scale_is_fp32 || zero_point_is_fp32) &&
        src.GetDataType() == ml_drift::DataType::kFloat16;
    const bool exact_x_grid = (x_tasks % op->work_group_size_.x) == 0;
    op->code_ = GenerateCode(
        src.GetDataType(), storage_type, UseInt2BitmaskUnpack(), acc_r_in_fp32,
        outs_per_thread, seq_len, split_group_outs, k_unroll, exact_x_grid,
        is_blockwise, src_group_size, blockwise_sub_splits, has_zero_point,
        has_bias, wide_sync_mode, use_wave32_red, op->work_group_size_);
    op->flops_ = static_cast<uint64_t>(seq_len) * weights.shape.o *
                 weights.shape.i * 2ULL;
    return op;
  }

 private:
  // Generates the UCL source for a single-token or small-batch (`seq_len <= 5`)
  // Metal quantized GEMV kernel with optional split-K (`wg.y > 1`) reduction.
  //
  // Example generated structure for blockwise Q4_0 (`storage_type = kUint4`,
  // `seq_len = 1`, `outs_per_thread = 2`, `wg = {32, 4, 1}`,
  // `use_wave32_red = true`):
  //
  //   MAIN_FUNCTION($0) {
  //     int base_task = ucl::GetGlobalId<0>();
  //     int tid_x = ucl::GetLocalId<0>();  // output slice task within WG
  //     int tid_y = ucl::GetLocalId<1>();  // split-K stripe (0..WG_SIZE_Y-1)
  //     int base_dst_s = base_task * 2;
  //     Type r0 = 0, r1 = 0;               // running output accumulators
  //     for (int g = tid_y; g < args.src_groups; g += WG_SIZE_Y) {
  //       // 1. Per-block integer accumulators (even/odd nibble split + x_sum):
  //       Type2 baccev0 = 0, baccod0 = 0, baccev1 = 0, baccod1 = 0;
  //       SType bx_sum = 0;
  //       // 2. Inner K-loop (unrolled by `eff_unroll`):
  //       //    - Issue activation & packed uint4 weight loads back-to-back.
  //       //    - Unpack nibbles via `AppendUnpackAccumulate` and FMA into
  //       bacc.
  //       // 3. Apply per-block scales & zero-point offset
  //       (`AppendApplyScaleBias`):
  //       //    r0 += scale0 * combine(baccev0, baccod0) + bias0 * bx_sum;
  //       //    r1 += scale1 * combine(baccev1, baccod1) + bias1 * bx_sum;
  //     }
  //     // 4. Reduce `r0, r1` across `tid_y` (threadgroup + Wave32 shuffle),
  //     //    add optional bias, and write to `args.dst_tensor`.
  //   }
  static std::string GenerateCode(
      ml_drift::DataType src_dtype, ml_drift::DataType storage_type,
      bool int2_bitmask, bool acc_r_in_fp32, int outs_per_thread, int seq_len,
      bool split_group_outs, int k_unroll, bool exact_x_grid, bool is_blockwise,
      int src_group_size, int blockwise_sub_splits, bool has_zero_point,
      bool has_bias, int wide_sync_mode, bool use_wave32_red,
      const ml_drift::int3& wg) {
    const int num_accs = seq_len * outs_per_thread;
    const bool wg_reduction = wg.y > 1;
    const bool split_even_odd = storage_type == ml_drift::DataType::kUint4;
    const int prescale_shift = InputPrescaleShift(src_dtype, storage_type);
    const int chunk_slices = ChunkSlices(storage_type);
    const bool track_x_sum = has_zero_point ||
                             storage_type == ml_drift::DataType::kUint2 ||
                             storage_type == ml_drift::DataType::kUint4;
    const ml_drift::DataType r_dtype =
        acc_r_in_fp32 ? ml_drift::DataType::kFloat32 : src_dtype;
    const std::string zero_val = ml_drift::GetZeroValue(src_dtype);
    const std::string r_zero_val = ml_drift::GetZeroValue(r_dtype);
    const bool sync_needs_uniform_tail = (wide_sync_mode > 0) && !exact_x_grid;
    const std::string row_stride_expr =
        split_group_outs ? "args.dst_slices" : "args.x_tasks";
    const std::string col_base_expr =
        split_group_outs ? "base_dst_s" : "base_task";
    const WeightStepConfig step_cfg{
        .storage_type = storage_type,
        .int2_bitmask = int2_bitmask,
        .outs_per_thread = outs_per_thread,
        .seq_len = seq_len,
        .split_group_outs = split_group_outs,
        .prescale_shift = prescale_shift,
        .track_x_sum = track_x_sum,
        .sync_needs_uniform_tail = sync_needs_uniform_tail,
        .wide_sync_mode = wide_sync_mode,
    };

    std::string c;
    c += "MAIN_FUNCTION($0) {\n";
    c += "  int base_task = ucl::GetGlobalId<0>();\n";
    if (wg_reduction || sync_needs_uniform_tail) {
      c += "  if (ucl::GetGroupId<0>() * WG_SIZE_X >= args.x_tasks) return;\n";
    } else if (!exact_x_grid) {
      c += "  if (base_task >= args.x_tasks) return;\n";
    }
    if (wg_reduction || split_group_outs) {
      c += "  int tid_x = ucl::GetLocalId<0>();\n";
    }
    if (wg_reduction) {
      c += "  int tid_y = ucl::GetLocalId<1>();\n";
    }
    if (split_group_outs) {
      absl::StrAppend(&c, "  int base_dst_s = ucl::GetGroupId<0>() * (",
                      outs_per_thread, " * WG_SIZE_X) + tid_x;\n");
    } else {
      absl::StrAppend(&c, "  int base_dst_s = base_task * ", outs_per_thread,
                      ";\n");
    }
    for (int slot = 0; slot < num_accs; ++slot) {
      absl::StrAppend(&c, "  RType r", slot, " = ucl::Init<RType>(", r_zero_val,
                      ");\n");
    }

    if (wg_reduction && !exact_x_grid) {
      c += "  if (base_task < args.x_tasks) {\n";
    }

    const std::string y_start = wg_reduction ? "tid_y" : "0";
    const std::string y_step = wg_reduction ? "WG_SIZE_Y" : "1";
    if (is_blockwise) {
      const int sub_slices = src_group_size / blockwise_sub_splits;
      const int eff_unroll =
          (sub_slices % k_unroll == 0 &&
           (sub_slices <= chunk_slices || chunk_slices % k_unroll == 0))
              ? k_unroll
              : 1;
      if (blockwise_sub_splits > 1) {
        absl::StrAppend(&c, "  int total_y_tasks = args.src_groups * ",
                        blockwise_sub_splits, ";\n");
        absl::StrAppend(&c, "  for (int y_task = ", y_start,
                        "; y_task < total_y_tasks; y_task += ", y_step,
                        ") {\n");
        absl::StrAppend(&c, "    int g = y_task / ", blockwise_sub_splits,
                        ";\n");
        absl::StrAppend(&c, "    int sub = y_task % ", blockwise_sub_splits,
                        ";\n");
        absl::StrAppend(&c, "    int base_src_s = g * ", src_group_size,
                        " + sub * ", sub_slices, ";\n");
      } else {
        absl::StrAppend(&c, "  for (int g = ", y_start,
                        "; g < args.src_groups; g += ", y_step, ") {\n");
        absl::StrAppend(&c, "    int base_src_s = g * ", src_group_size, ";\n");
      }
      absl::StrAppend(&c, "    int linear_idx = base_src_s * ", row_stride_expr,
                      " + ", col_base_expr, ";\n");
      if (sub_slices <= chunk_slices) {
        AppendAccumulatorDecls(num_accs, split_even_odd, zero_val, "    ",
                               "bacc", &c);
        if (track_x_sum) {
          for (int t = 0; t < seq_len; ++t) {
            absl::StrAppend(&c, "    SType bx_sum", TokSuffix(seq_len, t),
                            " = ", zero_val, ";\n");
          }
        }
        absl::StrAppend(&c, "    for (int k = 0; k < ", sub_slices,
                        "; k += ", eff_unroll, ") {\n");
        c += "      int src_s = base_src_s + k;\n";
        AppendWeightSteps(step_cfg, eff_unroll, "bacc", "bx_sum", "src_s", "1",
                          "linear_idx", row_stride_expr, &c);
        absl::StrAppend(&c, "      linear_idx += ", eff_unroll, " * ",
                        row_stride_expr, ";\n");
        c += "    }\n";
        if (sync_needs_uniform_tail) {
          c += "    if (base_task < args.x_tasks) {\n";
        }
        AppendApplyScaleBias(storage_type, int2_bitmask, acc_r_in_fp32,
                             outs_per_thread, seq_len, split_group_outs,
                             prescale_shift, /*is_blockwise=*/true,
                             has_zero_point, "bacc", "bx_sum", "r", "+=", &c);
        if (sync_needs_uniform_tail) {
          c += "    }\n";
        }
        if (wide_sync_mode == 1) {
          c += "    ucl::SyncThreads<WorkGroup, None>();\n";
        }
      } else {
        absl::StrAppend(&c, "    for (int k0 = 0; k0 < ", sub_slices,
                        "; k0 += ", chunk_slices, ") {\n");
        AppendAccumulatorDecls(num_accs, split_even_odd, zero_val, "      ",
                               "bacc", &c);
        if (track_x_sum) {
          for (int t = 0; t < seq_len; ++t) {
            absl::StrAppend(&c, "      SType bx_sum", TokSuffix(seq_len, t),
                            " = ", zero_val, ";\n");
          }
        }
        absl::StrAppend(&c, "      int k_end = min(k0 + ", chunk_slices, ", ",
                        sub_slices, ");\n");
        absl::StrAppend(
            &c, "      for (int k = k0; k < k_end; k += ", eff_unroll, ") {\n");
        c += "        int src_s = base_src_s + k;\n";
        AppendWeightSteps(step_cfg, eff_unroll, "bacc", "bx_sum", "src_s", "1",
                          "linear_idx", row_stride_expr, &c);
        absl::StrAppend(&c, "        linear_idx += ", eff_unroll, " * ",
                        row_stride_expr, ";\n");
        c += "      }\n";
        if (sync_needs_uniform_tail) {
          c += "      if (base_task < args.x_tasks) {\n";
        }
        AppendApplyScaleBias(storage_type, int2_bitmask, acc_r_in_fp32,
                             outs_per_thread, seq_len, split_group_outs,
                             prescale_shift, /*is_blockwise=*/true,
                             has_zero_point, "bacc", "bx_sum", "r", "+=", &c);
        if (sync_needs_uniform_tail) {
          c += "      }\n";
        }
        if (wide_sync_mode == 1) {
          c += "      ucl::SyncThreads<WorkGroup, None>();\n";
        }
        c += "    }\n";
      }
      c += "  }\n";
    } else {
      c += "  int src_slices = args.src_tensor.Slices();\n";
      absl::StrAppend(&c, "  int linear_idx = ", y_start, " * ",
                      row_stride_expr, " + ", col_base_expr, ";\n");
      absl::StrAppend(&c, "  int linear_step = ", y_step, " * ",
                      row_stride_expr, ";\n");
      absl::StrAppend(&c, "  int chunk_step = ", chunk_slices, " * ", y_step,
                      ";\n");
      // Hoist per-channel scale/bias once before the chunk loop for
      // `outs_per_thread == 1` (and `split_group_outs` INT8 where `outs == 2`).
      const bool hoist_scales = (outs_per_thread == 1 || split_group_outs) &&
                                !sync_needs_uniform_tail;
      if (hoist_scales) {
        const int range_shift =
            storage_type == ml_drift::DataType::kUint4
                ? 8
                : (storage_type == ml_drift::DataType::kUint2 ? 2 : 0);
        const bool needs_bias = range_shift != 0 || has_zero_point;
        const char* rescale_lit = prescale_shift == 4 ? "16.0f" : "4.0f";
        for (int u = 0; u < outs_per_thread; ++u) {
          const std::string ds = DstSliceExprFor(u, split_group_outs);
          absl::StrAppend(&c, "  RType ws_base_", u,
                          " = ucl::Convert<RType>(args.weights_scale.Read(", ds,
                          "));\n");
          if (prescale_shift > 0) {
            absl::StrAppend(&c, "  ws_base_", u, " *= ucl::Init<RSType>(",
                            rescale_lit, ");\n");
          }
          if (storage_type == ml_drift::DataType::kUint4) {
            absl::StrAppend(&c, "  RType ws_acc_", u, " = ws_base_", u,
                            " * ucl::Init<RType>(16.0f, 1.0f, 16.0f, 1.0f);\n");
          } else if (storage_type == ml_drift::DataType::kUint2 &&
                     !int2_bitmask) {
            absl::StrAppend(&c, "  RType ws_acc_", u, " = ws_base_", u,
                            " * ucl::Init<RType>(4.0f, 4.0f, 4.0f, 1.0f);\n");
          } else {
            absl::StrAppend(&c, "  RType ws_acc_", u, " = ws_base_", u, ";\n");
          }
          if (needs_bias) {
            if (has_zero_point) {
              absl::StrAppend(
                  &c, "  RType wzp_", u,
                  " = ucl::Convert<RType>(args.weights_zero_point.Read(", ds,
                  "));\n");
              if (range_shift != 0) {
                absl::StrAppend(&c, "  RType wb_hoist_", u, " = -ws_base_", u,
                                " * (ucl::Init<RType>(", range_shift,
                                ".0f) + wzp_", u, ");\n");
              } else {
                absl::StrAppend(&c, "  RType wb_hoist_", u, " = -ws_base_", u,
                                " * wzp_", u, ";\n");
              }
            } else {
              absl::StrAppend(&c, "  RType wb_hoist_", u, " = -ws_base_", u,
                              " * ucl::Init<RType>(", range_shift, ".0f);\n");
            }
          }
        }
      }
      absl::StrAppend(&c, "  for (int src_base = ", y_start,
                      "; src_base < src_slices; src_base += chunk_step) {\n");
      AppendAccumulatorDecls(num_accs, split_even_odd, zero_val, "    ", "acc",
                             &c);
      if (track_x_sum) {
        for (int t = 0; t < seq_len; ++t) {
          absl::StrAppend(&c, "    SType x_sum", TokSuffix(seq_len, t), " = ",
                          zero_val, ";\n");
        }
      }
      c += "    int src_end = min(src_base + chunk_step, src_slices);\n";
      c += "    int src_s = src_base;\n";
      if (k_unroll > 1) {
        absl::StrAppend(&c, "    for (; src_s + ", (k_unroll - 1), " * ",
                        y_step, " < src_end; src_s += ", k_unroll, " * ",
                        y_step, ") {\n");
        AppendWeightSteps(step_cfg, k_unroll, "acc", "x_sum", "src_s", y_step,
                          "linear_idx", "linear_step", &c);
        absl::StrAppend(&c, "      linear_idx += ", k_unroll,
                        " * linear_step;\n");
        c += "    }\n";
      }
      absl::StrAppend(&c, "    for (; src_s < src_end; src_s += ", y_step,
                      ") {\n");
      AppendWeightSteps(step_cfg, 1, "acc", "x_sum", "src_s", y_step,
                        "linear_idx", "linear_step", &c);
      c += "      linear_idx += linear_step;\n";
      c += "    }\n";
      if (hoist_scales) {
        const bool needs_bias = has_zero_point ||
                                storage_type == ml_drift::DataType::kUint4 ||
                                storage_type == ml_drift::DataType::kUint2;
        for (int u = 0; u < outs_per_thread; ++u) {
          for (int t = 0; t < seq_len; ++t) {
            const int slot = t * outs_per_thread + u;
            const std::string raw_acc_vec =
                split_even_odd ? absl::StrCat("ucl::Init<Type>(accev", slot,
                                              ".x, accod", slot, ".x, accev",
                                              slot, ".y, accod", slot, ".y)")
                               : absl::StrCat("acc", slot);
            const std::string acc_vec =
                acc_r_in_fp32
                    ? absl::StrCat("ucl::Convert<RType>(", raw_acc_vec, ")")
                    : raw_acc_vec;
            if (needs_bias) {
              const std::string xs_expr =
                  acc_r_in_fp32 ? absl::StrCat("ucl::Convert<RSType>(x_sum",
                                               TokSuffix(seq_len, t), ")")
                                : absl::StrCat("x_sum", TokSuffix(seq_len, t));
              absl::StrAppend(&c, "    r", slot, " += ", acc_vec, " * ws_acc_",
                              u, " + ", xs_expr, " * wb_hoist_", u, ";\n");
            } else {
              absl::StrAppend(&c, "    r", slot, " += ", acc_vec, " * ws_acc_",
                              u, ";\n");
            }
          }
        }
      } else {
        if (sync_needs_uniform_tail) {
          c += "    if (base_task < args.x_tasks) {\n";
        }
        AppendApplyScaleBias(storage_type, int2_bitmask, acc_r_in_fp32,
                             outs_per_thread, seq_len, split_group_outs,
                             prescale_shift, /*is_blockwise=*/false,
                             has_zero_point, "acc", "x_sum", "r", "+=", &c);
        if (sync_needs_uniform_tail) {
          c += "    }\n";
        }
      }
      if (wide_sync_mode == 1) {
        c += "    ucl::SyncThreads<WorkGroup, None>();\n";
      }
      c += "  }\n";
    }

    if (wg_reduction) {
      if (!exact_x_grid) {
        c += "  }\n";
      }
      if (use_wave32_red) {
        // Every 32-lane Apple SIMD-group holds `simd_y = 32 / wg.x` consecutive
        // `tid_y` rows for each `tid_x` at lane offsets `wg.x, 2*wg.x, ...,
        // 16`. Reduce within each SIMD-group in registers (zero barriers, zero
        // local memory), then reduce across the `<= 8` SIMD-groups with 1
        // barrier.
        const int simd_y = 32 / wg.x;
        const int num_simds = wg.y / simd_y;
        for (int stride = wg.x; stride < 32; stride *= 2) {
          for (int slot = 0; slot < num_accs; ++slot) {
            absl::StrAppend(&c, "  r", slot, " += simd_shuffle_xor(r", slot,
                            ", ", stride, "u);\n");
          }
        }
        if (num_simds == 1) {
          c += exact_x_grid
                   ? "  if (tid_y != 0) return;\n"
                   : "  if (tid_y != 0 || base_task >= args.x_tasks) return;\n";
        } else {
          const int plane_stride = num_simds * wg.x;
          absl::StrAppend(&c, "  __local RType shared_red[",
                          num_accs * plane_stride, "];\n");
          absl::StrAppend(&c, "  if ((tid_y & ", simd_y - 1, ") == 0) {\n");
          absl::StrAppend(&c, "    int simd_id = tid_y / ", simd_y, ";\n");
          for (int slot = 0; slot < num_accs; ++slot) {
            absl::StrAppend(&c, "    shared_red[", slot * plane_stride,
                            " + simd_id * WG_SIZE_X + tid_x] = r", slot, ";\n");
          }
          c += "  }\n";
          c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
          c += exact_x_grid
                   ? "  if (tid_y != 0) return;\n"
                   : "  if (tid_y != 0 || base_task >= args.x_tasks) return;\n";
          for (int slot = 0; slot < num_accs; ++slot) {
            for (int s = 1; s < num_simds; ++s) {
              absl::StrAppend(&c, "  r", slot, " += shared_red[",
                              slot * plane_stride + s * wg.x, " + tid_x];\n");
            }
          }
        }
      } else {
        const int red_elems = num_accs * wg.x * wg.y;
        absl::StrAppend(&c, "  __local RType shared_red[", red_elems, "];\n");
        const int plane_stride = wg.x * wg.y;
        for (int slot = 0; slot < num_accs; ++slot) {
          absl::StrAppend(&c, "  shared_red[", slot * plane_stride,
                          " + tid_y * WG_SIZE_X + tid_x] = r", slot, ";\n");
        }
        if (wg.y <= 8) {
          c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
          c += exact_x_grid
                   ? "  if (tid_y != 0) return;\n"
                   : "  if (tid_y != 0 || base_task >= args.x_tasks) return;\n";
          for (int slot = 0; slot < num_accs; ++slot) {
            for (int y = 1; y < wg.y; ++y) {
              absl::StrAppend(&c, "  r", slot, " += shared_red[",
                              slot * plane_stride + y * wg.x, " + tid_x];\n");
            }
          }
        } else {
          c +=
              "  for (int stride = WG_SIZE_Y / 2; stride > 0; stride /= 2) {\n";
          c += "    ucl::SyncThreads<WorkGroup, Local>();\n";
          c += "    if (tid_y < stride) {\n";
          for (int slot = 0; slot < num_accs; ++slot) {
            absl::StrAppend(&c, "      r", slot, " += shared_red[",
                            slot * plane_stride,
                            " + (tid_y + stride) * WG_SIZE_X + tid_x];\n");
            absl::StrAppend(&c, "      shared_red[", slot * plane_stride,
                            " + tid_y * WG_SIZE_X + tid_x] = r", slot, ";\n");
          }
          c += "    }\n";
          c += "  }\n";
          c += exact_x_grid
                   ? "  if (tid_y != 0) return;\n"
                   : "  if (tid_y != 0 || base_task >= args.x_tasks) return;\n";
        }
      }
    } else if (sync_needs_uniform_tail) {
      c += "  if (base_task >= args.x_tasks) return;\n";
    }

    for (int u = 0; u < outs_per_thread; ++u) {
      const std::string dst_s_expr = DstSliceExprFor(u, split_group_outs);
      c += "  {\n";
      if (has_bias) {
        absl::StrAppend(
            &c, "    RType b_val = ucl::Convert<RType>(args.biases.Read(",
            dst_s_expr, "));\n");
      }
      for (int t = 0; t < seq_len; ++t) {
        const int slot = t * outs_per_thread + u;
        if (has_bias) {
          absl::StrAppend(&c, "    r", slot, " += b_val;\n");
        }
        absl::StrAppend(&c, "    args.dst_tensor::type res_value_", t,
                        " = ucl::Convert<args.dst_tensor::type>(r", slot,
                        ");\n");
        absl::StrAppend(&c, "    args.dst_tensor.Write(res_value_", t, ", ", t,
                        ", 0, ", dst_s_expr, ", 0);\n");
      }
      c += "  }\n";
    }
    c += "}\n";

    absl::StrReplaceAll({{"RSType", ml_drift::ToUclDataType(r_dtype, 1)},
                         {"RType", ml_drift::ToUclDataType(r_dtype, 4)},
                         {"SType", ml_drift::ToUclDataType(src_dtype, 1)},
                         {"Type2", ml_drift::ToUclDataType(src_dtype, 2)},
                         {"Type", ml_drift::ToUclDataType(src_dtype, 4)},
                         {"WG_SIZE_X", std::to_string(wg.x)},
                         {"WG_SIZE_Y", std::to_string(wg.y)}},
                        &c);
    return c;
  }

  int x_tasks_ = 1;
};

}  // namespace

std::optional<ml_drift::GpuModelBuilder::TensorHandle>
TryAddMetalDecodeQuantizedFullyConnected(
    ml_drift::GpuModelBuilder* builder,
    const ml_drift::GpuModelBuilder::TensorHandle& src,
    const ml_drift::GpuModelBuilder::Weights& weights,
    const ml_drift::GpuModelBuilder::TensorHandle* biases,
    absl::string_view op_name) {
  if (builder == nullptr || !MetalDecodeFcEnabled(builder->gpu_info())) {
    return std::nullopt;
  }
  const ml_drift::BHWC src_shape = src.tensor_desc.GetBHWCShape();
  const int max_w = MaxSmallBatchTokens();
  if (src_shape.b != 1 || src_shape.h != 1 || src_shape.w < 1 ||
      src_shape.w > max_w) {
    return std::nullopt;
  }
  if (weights.shape.h != 1 || weights.shape.w != 1 || weights.shape.o <= 0 ||
      weights.shape.i <= 0 || src_shape.c != weights.shape.i) {
    return std::nullopt;
  }
  if (weights.desc.layout != ml_drift::WeightsLayout::kOSpatialIOGroupI4O4 ||
      weights.weights.tensor_desc.GetStorageType() !=
          ml_drift::TensorStorageType::kBuffer) {
    return std::nullopt;
  }
  const int dst_slices = ml_drift::DivideRoundUp(weights.shape.o, 4);
  if (weights.desc.GetOutputGroupSize() != dst_slices) return std::nullopt;
  if (weights.desc.type != ml_drift::DataType::kUint2 &&
      weights.desc.type != ml_drift::DataType::kUint4 &&
      weights.desc.type != ml_drift::DataType::kUint8) {
    return std::nullopt;
  }
  const ml_drift::DataType src_dtype = src.tensor_desc.GetDataType();
  if (src_dtype != ml_drift::DataType::kFloat16 &&
      src_dtype != ml_drift::DataType::kFloat32) {
    return std::nullopt;
  }
  if (builder->GetConvPrecision(src_dtype) ==
      ml_drift::CalculationsPrecision::kF32F16) {
    return std::nullopt;
  }
  if (!weights.scale.has_value() || weights.scale_zp_shape.h != 1 ||
      weights.scale_zp_shape.w != 1 || weights.scale_zp_shape.o <= 1) {
    return std::nullopt;
  }
  const int src_slices = ml_drift::DivideRoundUp(weights.shape.i, 4);
  if (weights.scale_zp_shape.i > 1 &&
      src_slices % weights.scale_zp_shape.i != 0) {
    return std::nullopt;
  }

  ml_drift::BHWC dst_shape = src_shape;
  dst_shape.c = weights.shape.o;
  ml_drift::GpuModelBuilder::TensorHandle dst =
      builder->AddTensor(dst_shape, src_dtype);
  const ml_drift::TensorDescriptor* bias_desc =
      biases != nullptr ? &biases->tensor_desc : nullptr;
  const ml_drift::TensorDescriptor* zero_point_desc =
      weights.zero_point.has_value() ? &weights.zero_point->tensor_desc
                                     : nullptr;

  std::unique_ptr<ml_drift::GPUOperation> op = MetalDecodeQuantizedFc::Create(
      builder->gpu_info(), src.tensor_desc, dst.tensor_desc, weights,
      weights.scale->tensor_desc, zero_point_desc, bias_desc);
  std::vector<ml_drift::GpuModelBuilder::ValueId> input_ids = {
      src.id, weights.weights.id, weights.scale->id};
  if (weights.zero_point.has_value()) {
    input_ids.push_back(weights.zero_point->id);
  }
  if (biases != nullptr) {
    input_ids.push_back(biases->id);
  }
  builder->AddGpuOperation(input_ids, {dst.id}, std::move(op),
                           absl::StrCat(op_name, "_metal_decode"));
  return dst;
}

}  // namespace litert::tensor
