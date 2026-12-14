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

#include "ml_drift_delegate/delegate/composite/kronecker_rotation_kernel.h"

#include <algorithm>
#include <any>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/kernel_info.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/buffer_desc.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/tuning_type.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift

namespace litert::ml_drift {
namespace {

using ::ml_drift::Axis;
using ::ml_drift::BHWC;
using ::ml_drift::GpuInfo;
using ::ml_drift::GpuModelBuilder;
using ::ml_drift::GPUOperation;
using ::ml_drift::int3;
using ::ml_drift::KernelInfo;
using ::ml_drift::TensorDescriptor;
using ::ml_drift::TensorFloat32;
using ::ml_drift::TuningType;

// Conservative shared-memory cap (8 KiB = 512 float4s) so the fused kernel
// fits within WebGPU's 16 KiB minimum workgroup storage limit while keeping
// high occupancy on 32 KiB Apple Silicon / mobile GPUs.
constexpr int kMaxFusedSmemBytes = 8192;
constexpr int kMaxFusedOuterSize = 256;
constexpr int kMaxTokensPerWg = 8;

// Cap per-workgroup threadgroup memory for the Apple Metal `simdgroup_matrix`
// kernel at 16 KiB so at least 2 workgroups fit concurrently on each 32 KiB
// Apple GPU core, and cap per-warp 8x8 accumulator tiles at 16 (32 FP32
// registers per thread) to avoid register spills.
constexpr int kMaxAppleMmaSmemBytes = 16384;
constexpr int kMaxAppleMmaTilesPerWarp = 16;

// Minimum token and channel counts for the 2-pass coalesced Apple Metal MMA /
// Apple10 NAX prefill paths on `kDCHWBC4` / `kXisWBDC4YisHC` layouts (where
// consecutive tokens within the same channel slice are contiguous in memory).
// Below these thresholds the single-dispatch fused kernel stays faster because
// per-token working sets fit in cache and avoid an extra dispatch. Large-batch
// MoE hidden projections (e.g., `W >= 1024, C = 512`) also benefit from the
// coalesced 2-pass layout.
constexpr int kMinAppleMmaCoalescedPrefillTokens = 64;
constexpr int kMinAppleMmaCoalescedPrefillChannels = 2048;
constexpr int kMinAppleMmaLargeBatchPrefillTokens = 1024;
constexpr int kMinAppleMmaLargeBatchPrefillChannels = 512;

constexpr char kAppleMmaHelperCode[] = R"(#include <metal_simdgroup_matrix>

inline float2 mma_f16_f32_8x8(half2 A, half2 B, float2 C) {
  metal::simdgroup_matrix<float, 8, 8> D_mat;
  metal::simdgroup_matrix<half, 8, 8> A_mat;
  metal::simdgroup_matrix<half, 8, 8> B_mat;
  metal::simdgroup_matrix<float, 8, 8> C_mat;
  reinterpret_cast<thread half2&>(A_mat.thread_elements()) = A;
  reinterpret_cast<thread half2&>(B_mat.thread_elements()) = B;
  reinterpret_cast<thread float2&>(C_mat.thread_elements()) = C;
  metal::simdgroup_multiply_accumulate(D_mat, A_mat, B_mat, C_mat);
  return reinterpret_cast<thread float2&>(D_mat.thread_elements());
}

)";

// Apple `simdgroup_matrix<T, 8, 8>` lane-to-(row, col) fragment mapping.
inline void AppleMma8x8Coords(int lane_id, int* sm, int* sn) {
  const int qid = lane_id >> 2;
  *sm = (qid & 4) + ((lane_id >> 1) & 3);
  *sn = ((qid & 2) << 1) + ((lane_id & 1) << 1);
}

// Packs `B1 = R_inner^T` (`B1[k, n] = weights[n * inner_size + k]`) into
// `BHWC(1, inner_size / 8, (inner_size / 16) * 32, 4)` so `lane_id` at
// `(x = k_pair * 32 + lane_id, y = n_tile)` loads a single coalesced `half4`
// holding two 8x8 MMA B-fragments (`.xy` for `k_pair * 16 + 0..7` and `.zw`
// for `k_pair * 16 + 8..15`).
TensorFloat32 MakeAppleMmaInnerWeights(int inner_size,
                                       const std::vector<float>& weights) {
  const int n_tiles = inner_size / 8;
  const int k_pairs = inner_size / 16;
  const int width = k_pairs * 32;
  TensorFloat32 tensor;
  tensor.shape = BHWC(1, n_tiles, width, 4);
  tensor.data.resize(tensor.shape.DimensionsProduct());
  for (int nt = 0; nt < n_tiles; ++nt) {
    for (int kp = 0; kp < k_pairs; ++kp) {
      for (int lane = 0; lane < 32; ++lane) {
        int sm = 0;
        int sn = 0;
        AppleMma8x8Coords(lane, &sm, &sn);
        const size_t dst =
            (static_cast<size_t>(nt) * width + kp * 32 + lane) * 4;
        const int n0 = nt * 8 + sn;
        const int n1 = n0 + 1;
        const int k0 = kp * 16 + sm;
        const int k1 = k0 + 8;
        tensor.data[dst + 0] =
            weights[static_cast<size_t>(n0) * inner_size + k0];
        tensor.data[dst + 1] =
            weights[static_cast<size_t>(n1) * inner_size + k0];
        tensor.data[dst + 2] =
            weights[static_cast<size_t>(n0) * inner_size + k1];
        tensor.data[dst + 3] =
            weights[static_cast<size_t>(n1) * inner_size + k1];
      }
    }
  }
  return tensor;
}

// Packs `A2 = R_outer` (`A2[r, j] = weights[r * outer_size + j]`) into
// `BHWC(1, outer_size / 8, (outer_size / 16) * 32, 4)` so `lane_id` at
// `(x = j_pair * 32 + lane_id, y = m_tile)` loads a single coalesced `half4`
// holding two 8x8 MMA A-fragments (`.xy` for `j_pair * 16 + 0..7` and `.zw`
// for `j_pair * 16 + 8..15`).
TensorFloat32 MakeAppleMmaOuterWeights(int outer_size,
                                       const std::vector<float>& weights) {
  const int m_tiles = outer_size / 8;
  const int j_pairs = outer_size / 16;
  const int width = j_pairs * 32;
  TensorFloat32 tensor;
  tensor.shape = BHWC(1, m_tiles, width, 4);
  tensor.data.resize(tensor.shape.DimensionsProduct());
  for (int mt = 0; mt < m_tiles; ++mt) {
    for (int jp = 0; jp < j_pairs; ++jp) {
      for (int lane = 0; lane < 32; ++lane) {
        int sm = 0;
        int sn = 0;
        AppleMma8x8Coords(lane, &sm, &sn);
        const size_t dst =
            (static_cast<size_t>(mt) * width + jp * 32 + lane) * 4;
        const int r = mt * 8 + sm;
        const int j0 = jp * 16 + sn;
        const int j1 = j0 + 8;
        tensor.data[dst + 0] =
            weights[static_cast<size_t>(r) * outer_size + j0];
        tensor.data[dst + 1] =
            weights[static_cast<size_t>(r) * outer_size + j0 + 1];
        tensor.data[dst + 2] =
            weights[static_cast<size_t>(r) * outer_size + j1];
        tensor.data[dst + 3] =
            weights[static_cast<size_t>(r) * outer_size + j1 + 1];
      }
    }
  }
  return tensor;
}

// Lays out the `[inner_size, inner_size]` matrix of the inner stage as
// `BHWC(1, inner_size / 4, inner_size, 4)`: the texel at
// `(x = input channel, y = output slice)` holds the weights of that input
// channel for the 4 output channels of the slice, so the kernel accumulates a
// whole output slice from one uniform read per input channel.
TensorFloat32 MakeInnerStageWeights(int inner_size,
                                    const std::vector<float>& weights) {
  TensorFloat32 tensor;
  tensor.shape = BHWC(1, inner_size / 4, inner_size, 4);
  tensor.data.resize(tensor.shape.DimensionsProduct());
  for (int out_slice = 0; out_slice < inner_size / 4; ++out_slice) {
    for (int in_channel = 0; in_channel < inner_size; ++in_channel) {
      for (int lane = 0; lane < 4; ++lane) {
        const int out_channel = 4 * out_slice + lane;
        tensor.data[(static_cast<size_t>(out_slice) * inner_size + in_channel) *
                        4 +
                    lane] =
            weights[static_cast<size_t>(out_channel) * inner_size + in_channel];
      }
    }
  }
  return tensor;
}

// Lays out the `[outer_size, outer_size]` matrix of the outer stage as
// `BHWC(1, 1, outer_size, outer_size)`: row `x` holds the weights of output
// block `x`, 4 input blocks per slice.
TensorFloat32 MakeOuterStageWeights(int outer_size,
                                    const std::vector<float>& weights) {
  TensorFloat32 tensor;
  tensor.shape = BHWC(1, 1, outer_size, outer_size);
  tensor.data = weights;
  return tensor;
}

int SafeLimit(int reported, int fallback) {
  return reported > 0 ? reported : fallback;
}

uint32_t SafeGroupLimit(uint32_t reported, uint32_t fallback) {
  return reported > 0 ? reported : fallback;
}

// Work groups that a kernel whose code is generated for exactly
// `work_group_size` (it indexes by local id or uses work group memory, so it
// cannot shrink) offers for dispatch. When the compiled kernel supports fewer
// threads per work group, this is no dispatch, which fails tuning with an
// error, rather than a work group that the kernel cannot be launched with.
std::vector<int3> FixedWorkGroupIfSupported(const int3& work_group_size,
                                            const KernelInfo& kernel_info) {
  if (kernel_info.max_work_group_size > 0 &&
      work_group_size.x * work_group_size.y * work_group_size.z >
          kernel_info.max_work_group_size) {
    return {};
  }
  return {work_group_size};
}

int ChooseTokensPerTile(int total_tokens, int max_tokens_allowed) {
  int t = std::min(kMaxTokensPerWg, std::max(1, max_tokens_allowed));
  while (t > 1 && t > total_tokens) {
    t /= 2;
  }
  return t;
}

// Emits coordinate decoding from a linear token index `tok_var` in
// `[0, total_tokens)` into `X_k`, `Y_k` (and `B_k` if `has_batch`).
void AppendTokenCoords(std::string* c, int k, const std::string& tok_var,
                       const BHWC& shape, bool has_batch) {
  if (shape.b == 1 && shape.h == 1) {
    absl::StrAppend(c, "  int X", k, " = ", tok_var, ";\n");
    if (has_batch) {
      absl::StrAppend(c, "  int B", k, " = 0;\n");
    }
    return;
  }
  if (shape.b == 1) {
    absl::StrAppend(c, "  int Y", k, " = ", tok_var, " / args.src_w;\n");
    absl::StrAppend(c, "  int X", k, " = ", tok_var, " - Y", k,
                    " * args.src_w;\n");
    if (has_batch) {
      absl::StrAppend(c, "  int B", k, " = 0;\n");
    }
    return;
  }
  absl::StrAppend(c, "  int B", k, " = ", tok_var, " % args.src_b;\n");
  absl::StrAppend(c, "  int rem", k, " = ", tok_var, " / args.src_b;\n");
  absl::StrAppend(c, "  int Y", k, " = rem", k, " / args.src_w;\n");
  absl::StrAppend(c, "  int X", k, " = rem", k, " - Y", k, " * args.src_w;\n");
}

std::string TokenCoordArgs(int k, const BHWC& shape) {
  std::string y = (shape.b == 1 && shape.h == 1) ? "0" : absl::StrCat("Y", k);
  return absl::StrCat("X", k, ", ", y);
}

std::string TokenBatchSuffix(int k, bool has_batch) {
  return has_batch ? absl::StrCat(", B", k) : "";
}

struct AppleMmaKernelConfig {
  bool supported = false;
  int d_tile = 0;
  int m_per_warp = 0;
  int num_warps = 0;
  int ldt = 0;
  int num_d_tiles = 0;
  int total_tokens = 0;
};

int AppleMmaSmemStride(int d_tile) {
  // Choose `ldt / 2 = 4 * odd` (`half2` = 4 B = 1 bank) so all 8 rows x 4
  // column-pairs of an 8x8 MMA tile hit 32 distinct threadgroup memory banks.
  return (d_tile % 16 == 0) ? (d_tile + 8) : d_tile;
}

AppleMmaKernelConfig ChooseAppleMmaConfig(const BHWC& shape, int inner_size,
                                          int outer_size,
                                          const GpuInfo& gpu_info) {
  AppleMmaKernelConfig cfg;
  if (!gpu_info.IsApple() || !gpu_info.IsApiMetal() ||
      !gpu_info.apple_info.IsSIMDMatMulSupported() ||
      !gpu_info.metal_info.IsSIMDMatMulSupported()) {
    return cfg;
  }
  if (inner_size < 16 || inner_size % 16 != 0 || outer_size < 16 ||
      outer_size % 16 != 0) {
    return cfg;
  }
  const int64_t total_tokens_64 =
      static_cast<int64_t>(shape.b) * shape.h * shape.w;
  if (total_tokens_64 <= 0 ||
      total_tokens_64 > std::numeric_limits<int>::max()) {
    return cfg;
  }
  const int total_tokens = static_cast<int>(total_tokens_64);
  const int max_wg_x = SafeLimit(gpu_info.GetMaxWorkGroupSizeForX(), 256);
  const int max_wg_total = SafeLimit(gpu_info.GetMaxWorkGroupTotalSize(), 256);
  const uint32_t max_groups_x =
      SafeGroupLimit(gpu_info.GetMaxWorkGroupsCountForX(), 65535u);
  const uint32_t max_groups_y =
      SafeGroupLimit(gpu_info.GetMaxWorkGroupsCountForY(), 65535u);
  if (static_cast<uint32_t>(total_tokens) > max_groups_y) {
    return cfg;
  }
  const int max_warps = std::min(max_wg_x, max_wg_total) / 32;
  if (max_warps < 1) {
    return cfg;
  }

  int m_per_warp = 0;
  int d_tile = 0;
  if (total_tokens <= 4) {
    // Decode / tiny batch: maximize workgroup parallelism across Apple GPU
    // cores while minimizing per-warp MMA depth.
    if (outer_size == 16) {
      m_per_warp = 16;  // Single warp eliminates the workgroup barrier.
    } else if (outer_size / 8 <= std::min(8, max_warps)) {
      m_per_warp = 8;
    } else if (outer_size / 16 <= std::min(16, max_warps)) {
      m_per_warp = 16;
    } else {
      return cfg;
    }
    const int candidate = inner_size >= 32 ? 8 : 16;
    const int ldt = AppleMmaSmemStride(candidate);
    if (outer_size * ldt * 2 > kMaxAppleMmaSmemBytes ||
        (m_per_warp / 8) * (candidate / 8) > kMaxAppleMmaTilesPerWarp) {
      return cfg;
    }
    d_tile = candidate;
  } else {
    // Prefill: maximize input reuse and per-warp MMA tile density while
    // staying within 16 KiB threadgroup memory and 32 FP32 accumulator regs.
    if (outer_size / 16 <= std::min(16, max_warps)) {
      m_per_warp = 16;
    } else {
      return cfg;
    }
    const int m_tiles = m_per_warp / 8;
    for (int candidate : {64, 32, 16}) {
      if (inner_size % candidate != 0) continue;
      const int n_tiles = candidate / 8;
      const int ldt = AppleMmaSmemStride(candidate);
      if (m_tiles * n_tiles <= kMaxAppleMmaTilesPerWarp &&
          outer_size * ldt * 2 <= kMaxAppleMmaSmemBytes) {
        d_tile = candidate;
        break;
      }
    }
    if (d_tile == 0) {
      return cfg;
    }
  }

  const int num_warps = outer_size / m_per_warp;
  const int num_d_tiles = inner_size / d_tile;
  if (num_warps <= 0 || num_warps > max_warps ||
      static_cast<uint32_t>(num_d_tiles) > max_groups_x) {
    return cfg;
  }
  cfg.supported = true;
  cfg.d_tile = d_tile;
  cfg.m_per_warp = m_per_warp;
  cfg.num_warps = num_warps;
  cfg.ldt = AppleMmaSmemStride(d_tile);
  cfg.num_d_tiles = num_d_tiles;
  cfg.total_tokens = total_tokens;
  return cfg;
}

// Apple Metal FP16 `simdgroup_matrix<half, 8, 8>` fused 2-stage Kronecker
// rotation: `Y = rot_outer @ (X @ rot_inner^T)` with FP32 MMA accumulation.
//
// Each workgroup processes 1 token and a `d_tile`-column strip across all
// `outer_size` rows using `num_warps` SIMD groups (`m_per_warp` rows/warp):
//   - Stage 1 reads `X` directly from global/texture memory into `half2` MMA
//     fragments via 100%-utilized `half4` loads + 1-cycle `simd_shuffle_xor`
//     (no `X_smem` or pre-Stage-1 barrier), multiplies by pre-packed `B1 =
//     rot_inner^T`, and stages `T` into bank-conflict-free `T_smem`.
//   - Stage 2 multiplies pre-packed `A2 = rot_outer` by `T_smem` (reusing the
//     same FP32 accumulator registers) and packs `Y` back into `half4` slices
//     via `simd_shuffle_xor` for direct `dst_tensor.Write` (no `Y_smem` or
//     post-Stage-2 barrier).
class KroneckerRotationAppleMmaOp : public GPUOperation {
 public:
  KroneckerRotationAppleMmaOp(const BHWC& shape, int inner_size, int outer_size,
                              const AppleMmaKernelConfig& cfg, bool has_batch)
      : cfg_(cfg) {
    tensor_to_grid_ = ::ml_drift::TensorToGrid::kCustom;
    work_group_size_ = int3(32 * cfg.num_warps, 1, 1);
    if (!(shape.b == 1 && shape.h == 1)) {
      args_.AddInt("src_w", shape.w);
    }
    if (shape.b > 1) {
      args_.AddInt("src_b", shape.b);
    }
    code_ = GenerateCode(shape, inner_size, outer_size, cfg, has_batch);
  }

  int3 GetGridSize() const override {
    return int3(32 * cfg_.num_warps * cfg_.num_d_tiles, cfg_.total_tokens, 1);
  }

  std::vector<int3> GetPossibleKernelWorkGroups(
      TuningType, const GpuInfo&,
      const KernelInfo& kernel_info) const override {
    return FixedWorkGroupIfSupported(work_group_size_, kernel_info);
  }

 private:
  static std::string GenerateCode(const BHWC& shape, int inner_size,
                                  int outer_size,
                                  const AppleMmaKernelConfig& cfg,
                                  bool has_batch) {
    const int block_slices = inner_size / 4;
    const int m_tiles = cfg.m_per_warp / 8;
    const int n_tiles = cfg.d_tile / 8;
    const int k_pairs = inner_size / 16;
    const int j_pairs = outer_size / 16;
    const int smem_elems = outer_size * cfg.ldt;
    const std::string coord_args = TokenCoordArgs(0, shape);
    const std::string batch_suffix = TokenBatchSuffix(0, has_batch);

    std::string c = absl::StrCat(kAppleMmaHelperCode, "MAIN_FUNCTION($0) {\n");
    absl::StrAppend(&c, "  __local half T_smem[", smem_elems, "];\n");
    c += "  int tid = ucl::GetLocalId<0>();\n";
    c += "  int sg_id = tid >> 5;\n";
    c += "  int lane_id = tid & 31;\n";
    c += "  int qid = lane_id >> 2;\n";
    c += "  int sm = (qid & 4) + ((lane_id >> 1) & 3);\n";
    c += "  int sn = ((qid & 2) << 1) + ((lane_id & 1) << 1);\n";
    c += "  int s_sub = (qid >> 1) & 1;\n";
    c += "  int is_odd = lane_id & 1;\n";
    c += "  int d_tile_idx = ucl::GetGroupId<0>();\n";
    c += "  int tok = ucl::GetGroupId<1>();\n";
    AppendTokenCoords(&c, 0, "tok", shape, has_batch);
    absl::StrAppend(&c, "  int d_tile_base = d_tile_idx * ", n_tiles, ";\n");
    absl::StrAppend(&c, "  int d_slice_base = d_tile_idx * ", cfg.d_tile / 4,
                    ";\n");
    absl::StrAppend(&c, "  int m_tile_base = sg_id * ", m_tiles, ";\n");

    for (int mi = 0; mi < m_tiles; ++mi) {
      absl::StrAppend(&c, "  int row", mi, " = (m_tile_base + ", mi,
                      ") * 8 + sm;\n");
      absl::StrAppend(&c, "  int row_slice", mi, " = row", mi, " * ",
                      block_slices, ";\n");
    }

    // Stage 1: T = X @ R_inner^T.
    for (int mi = 0; mi < m_tiles; ++mi) {
      for (int ni = 0; ni < n_tiles; ++ni) {
        absl::StrAppend(&c, "  float2 acc_", mi, "_", ni, " = float2(0.0f);\n");
      }
    }
    if (k_pairs <= 8) {
      c += "  #pragma unroll\n";
    }
    absl::StrAppend(&c, "  for (int kp = 0; kp < ", k_pairs, "; ++kp) {\n");
    c += "    int k_s = kp * 4 + s_sub + (is_odd << 1);\n";
    c += "    int bx = kp * 32 + lane_id;\n";
    for (int mi = 0; mi < m_tiles; ++mi) {
      absl::StrAppend(&c, "    half4 vx", mi,
                      " = ucl::Convert<half4>(args.src_tensor.Read(",
                      coord_args, ", row_slice", mi, " + k_s", batch_suffix,
                      "));\n");
      absl::StrAppend(&c, "    half2 ph", mi,
                      " = as_type<half2>(simd_shuffle_xor("
                      "as_type<uint>(vx",
                      mi, ".zw), ushort(1)));\n");
      absl::StrAppend(&c, "    half2 pl", mi,
                      " = as_type<half2>(simd_shuffle_xor("
                      "as_type<uint>(vx",
                      mi, ".xy), ushort(1)));\n");
      absl::StrAppend(&c, "    half2 a", mi, "_k0 = (is_odd == 0) ? vx", mi,
                      ".xy : ph", mi, ";\n");
      absl::StrAppend(&c, "    half2 a", mi, "_k1 = (is_odd == 0) ? pl", mi,
                      " : vx", mi, ".zw;\n");
    }
    for (int ni = 0; ni < n_tiles; ++ni) {
      absl::StrAppend(&c, "    {\n");
      absl::StrAppend(&c,
                      "      half4 b01 = ucl::Convert<half4>("
                      "args.inner_weights.Read(bx, d_tile_base + ",
                      ni, ", 0));\n");
      for (int mi = 0; mi < m_tiles; ++mi) {
        absl::StrAppend(&c, "      acc_", mi, "_", ni, " = mma_f16_f32_8x8(a",
                        mi, "_k0, b01.xy, acc_", mi, "_", ni, ");\n");
        absl::StrAppend(&c, "      acc_", mi, "_", ni, " = mma_f16_f32_8x8(a",
                        mi, "_k1, b01.zw, acc_", mi, "_", ni, ");\n");
      }
      c += "    }\n";
    }
    c += "  }\n";

    // Stage T into bank-conflict-free threadgroup memory.
    for (int mi = 0; mi < m_tiles; ++mi) {
      absl::StrAppend(&c, "  {\n    int t_base = row", mi, " * ", cfg.ldt,
                      " + sn;\n");
      for (int ni = 0; ni < n_tiles; ++ni) {
        absl::StrAppend(&c,
                        "    *reinterpret_cast<__local half2*>(&T_smem[t_base "
                        "+ ",
                        ni * 8, "]) = half2(acc_", mi, "_", ni, ");\n");
      }
      c += "  }\n";
    }
    if (cfg.num_warps == 1) {
      c += "  ucl::SyncThreads<SubGroup, Local>();\n";
    } else {
      c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
    }

    // Stage 2: Y = R_outer @ T, reusing the same accumulator registers.
    for (int mi = 0; mi < m_tiles; ++mi) {
      for (int ni = 0; ni < n_tiles; ++ni) {
        absl::StrAppend(&c, "  acc_", mi, "_", ni, " = float2(0.0f);\n");
      }
    }
    if (j_pairs <= 8) {
      c += "  #pragma unroll\n";
    }
    absl::StrAppend(&c, "  for (int jp = 0; jp < ", j_pairs, "; ++jp) {\n");
    c += "    int ax = jp * 32 + lane_id;\n";
    for (int mi = 0; mi < m_tiles; ++mi) {
      absl::StrAppend(&c, "    half4 a2_", mi,
                      " = ucl::Convert<half4>(args.outer_weights.Read(ax, "
                      "m_tile_base + ",
                      mi, ", 0));\n");
    }
    absl::StrAppend(&c, "    int t0_row = (jp * 16 + sm) * ", cfg.ldt,
                    " + sn;\n");
    absl::StrAppend(&c, "    int t1_row = (jp * 16 + 8 + sm) * ", cfg.ldt,
                    " + sn;\n");
    for (int ni = 0; ni < n_tiles; ++ni) {
      absl::StrAppend(&c, "    {\n");
      absl::StrAppend(&c,
                      "      half2 t0 = *reinterpret_cast<const __local "
                      "half2*>(&T_smem[t0_row + ",
                      ni * 8, "]);\n");
      absl::StrAppend(&c,
                      "      half2 t1 = *reinterpret_cast<const __local "
                      "half2*>(&T_smem[t1_row + ",
                      ni * 8, "]);\n");
      for (int mi = 0; mi < m_tiles; ++mi) {
        absl::StrAppend(&c, "      acc_", mi, "_", ni, " = mma_f16_f32_8x8(a2_",
                        mi, ".xy, t0, acc_", mi, "_", ni, ");\n");
        absl::StrAppend(&c, "      acc_", mi, "_", ni, " = mma_f16_f32_8x8(a2_",
                        mi, ".zw, t1, acc_", mi, "_", ni, ");\n");
      }
      c += "    }\n";
    }
    c += "  }\n";

    // Pack MMA fragments back into `half4` slices via `simd_shuffle_xor` and
    // write directly to `dst_tensor`.
    for (int mi = 0; mi < m_tiles; ++mi) {
      absl::StrAppend(&c, "  {\n    int dst_base = row_slice", mi,
                      " + d_slice_base;\n");
      if (n_tiles == 1) {
        absl::StrAppend(&c, "    half2 y0_h = half2(acc_", mi, "_0);\n");
        c += "    half2 y0_p = as_type<half2>(simd_shuffle_xor("
             "as_type<uint>(y0_h), ushort(1)));\n";
        c += "    if (is_odd == 0) {\n";
        // `Write` takes a plain identifier: a linked elementwise operation
        // derives the name of its output variable from this argument.
        c += "      args.dst_tensor::type res = "
             "ucl::Convert<args.dst_tensor::type>(half4(y0_h, y0_p));\n";
        absl::StrAppend(&c, "      args.dst_tensor.Write(res, ", coord_args,
                        ", dst_base + s_sub", batch_suffix, ");\n");
        c += "    }\n";
      } else {
        for (int np = 0; np < n_tiles / 2; ++np) {
          absl::StrAppend(&c, "    {\n");
          absl::StrAppend(&c, "      half2 y0_h = half2(acc_", mi, "_", 2 * np,
                          ");\n");
          absl::StrAppend(&c, "      half2 y1_h = half2(acc_", mi, "_",
                          2 * np + 1, ");\n");
          c += "      half2 y0_p = as_type<half2>(simd_shuffle_xor("
               "as_type<uint>(y0_h), ushort(1)));\n";
          c += "      half2 y1_p = as_type<half2>(simd_shuffle_xor("
               "as_type<uint>(y1_h), ushort(1)));\n";
          c += "      half4 out_v = (is_odd == 0) ? half4(y0_h, y0_p) : "
               "half4(y1_p, y1_h);\n";
          c += "      args.dst_tensor::type res = "
               "ucl::Convert<args.dst_tensor::type>(out_v);\n";
          absl::StrAppend(&c, "      args.dst_tensor.Write(res, ", coord_args,
                          ", dst_base + ", np * 4,
                          " + s_sub + (is_odd << 1)", batch_suffix, ");\n");
          c += "    }\n";
        }
      }
      c += "  }\n";
    }
    c += "}\n";
    return c;
  }

  AppleMmaKernelConfig cfg_;
};

bool IsAppleCoalescedPrefillShapeEligible(const TensorDescriptor& src_desc,
                                          const BHWC& shape, int inner_size,
                                          int outer_size) {
  // Only beneficial when consecutive tokens within a slice are contiguous in
  // memory (`kDCHWBC4` / `kXisWBDC4YisHC`); on `CC4` layouts single-token MMA
  // is already coalesced along channels.
  if (src_desc.IsCC4Layout() || shape.b != 1 || shape.h != 1 ||
      shape.w < kMinAppleMmaCoalescedPrefillTokens) {
    return false;
  }
  if (inner_size < 16 || inner_size % 16 != 0 || outer_size < 16 ||
      outer_size % 16 != 0) {
    return false;
  }
  const int64_t channels = static_cast<int64_t>(inner_size) * outer_size;
  return channels >= kMinAppleMmaCoalescedPrefillChannels ||
         (shape.w >= kMinAppleMmaLargeBatchPrefillTokens &&
          channels >= kMinAppleMmaLargeBatchPrefillChannels);
}

// Row-major FP16 `B1 = R_inner^T` (`B1[k, n] = weights[n * inner_size + k]`)
// for Apple10 Metal 4.0 `mpp::tensor_ops::matmul2d`.
std::unique_ptr<::ml_drift::BufferDescriptor> MakeAppleNaxInnerWeightsBuffer(
    int inner_size, const std::vector<float>& weights) {
  auto desc = std::make_unique<::ml_drift::BufferDescriptor>();
  desc->element_type = ::ml_drift::DataType::kFloat16;
  desc->element_size = 1;
  const size_t count = static_cast<size_t>(inner_size) * inner_size;
  const size_t byte_size = count * sizeof(::ml_drift::half);
  desc->size = static_cast<int>(byte_size);
  desc->data.resize(byte_size);
  auto* dst = reinterpret_cast<::ml_drift::half*>(desc->data.data());
  for (int k = 0; k < inner_size; ++k) {
    for (int n = 0; n < inner_size; ++n) {
      dst[static_cast<size_t>(k) * inner_size + n] =
          ::ml_drift::half(weights[static_cast<size_t>(n) * inner_size + k]);
    }
  }
  return desc;
}

// Row-major FP16 `A2 = R_outer` (`A2[r, j] = weights[r * outer_size + j]`)
// for Apple10 Metal 4.0 `mpp::tensor_ops::matmul2d`.
std::unique_ptr<::ml_drift::BufferDescriptor> MakeAppleNaxOuterWeightsBuffer(
    int outer_size, const std::vector<float>& weights) {
  auto desc = std::make_unique<::ml_drift::BufferDescriptor>();
  desc->element_type = ::ml_drift::DataType::kFloat16;
  desc->element_size = 1;
  const size_t count = static_cast<size_t>(outer_size) * outer_size;
  const size_t byte_size = count * sizeof(::ml_drift::half);
  desc->size = static_cast<int>(byte_size);
  desc->data.resize(byte_size);
  auto* dst = reinterpret_cast<::ml_drift::half*>(desc->data.data());
  for (size_t i = 0; i < count; ++i) {
    dst[i] = ::ml_drift::half(weights[i]);
  }
  return desc;
}

struct AppleNaxPrefillConfig {
  bool supported = false;
  int total_tokens = 0;
  // Pass 1 (inner rotation): `T[m, n] = X[m, k] @ B1[k, n]`, 4 SIMD groups.
  int inner_m_tile = 0;
  int inner_n_tile = 0;
  int inner_k_tile = 0;
  int inner_num_t_tiles = 0;
  int inner_num_n_tiles = 0;
  // Pass 2 (outer rotation): `Y[m, n] = A2[m, k] @ T[k, n]`, `n = t_tile * 4`,
  // 4 SIMD groups.
  int outer_m_tile = 0;
  int outer_t_tile = 0;
  int outer_n_tile = 0;
  int outer_k_tile = 0;
  int outer_num_t_tiles = 0;
  int outer_num_m_tiles = 0;
};

AppleNaxPrefillConfig ChooseAppleNaxPrefillConfig(
    const TensorDescriptor& src_desc, const BHWC& shape, int inner_size,
    int outer_size, const GpuInfo& gpu_info) {
  AppleNaxPrefillConfig cfg;
  if (!gpu_info.IsApiMetal() || !gpu_info.IsApple() ||
      gpu_info.apple_info.gpu_family <
          ::ml_drift::AppleInfo::Family::kApple10 ||
      !gpu_info.metal_info.IsMslVersionEqualOrHigher(4, 0) ||
      gpu_info.metal_info.has_bugs_with_mpp) {
    return cfg;
  }
  if (!IsAppleCoalescedPrefillShapeEligible(src_desc, shape, inner_size,
                                            outer_size)) {
    return cfg;
  }
  const uint64_t inner_weight_bytes =
      static_cast<uint64_t>(inner_size) * inner_size * sizeof(::ml_drift::half);
  const uint64_t outer_weight_bytes =
      static_cast<uint64_t>(outer_size) * outer_size * sizeof(::ml_drift::half);
  const uint64_t max_weight_bytes =
      gpu_info.metal_info.buffer_max_size > 0
          ? std::min<uint64_t>(gpu_info.metal_info.buffer_max_size,
                               std::numeric_limits<int>::max())
          : static_cast<uint64_t>(std::numeric_limits<int>::max());
  if (inner_weight_bytes > max_weight_bytes ||
      outer_weight_bytes > max_weight_bytes) {
    return cfg;
  }

  const int max_wg_x = SafeLimit(gpu_info.GetMaxWorkGroupSizeForX(), 256);
  const int max_wg_total = SafeLimit(gpu_info.GetMaxWorkGroupTotalSize(), 256);
  const uint32_t max_groups_x =
      SafeGroupLimit(gpu_info.GetMaxWorkGroupsCountForX(), 65535u);
  const uint32_t max_groups_y =
      SafeGroupLimit(gpu_info.GetMaxWorkGroupsCountForY(), 65535u);
  const uint32_t max_groups_z =
      SafeGroupLimit(gpu_info.GetMaxWorkGroupsCountForZ(), 65535u);
  if (std::min(max_wg_x, max_wg_total) < 128) {
    return cfg;
  }

  // Pass 1 tiling: keep `c_local` (`m * n * 4 B`) and double-buffered `a_loc`
  // (`2 * m * k * 2 B`) within 16 KiB so multiple workgroups co-reside per
  // core.
  int inner_n_tile = 0;
  for (int cand : {128, 64, 32, 16}) {
    if (inner_size % cand == 0) {
      inner_n_tile = cand;
      break;
    }
  }
  if (inner_n_tile == 0) {
    return cfg;
  }
  const int inner_k_tile = (inner_size % 32 == 0) ? 32 : 16;
  const int inner_m_tile =
      (inner_n_tile == 128 || (shape.w <= 128 && inner_n_tile == 64)) ? 32 : 64;
  const int64_t inner_num_t_tiles =
      (static_cast<int64_t>(shape.w) + inner_m_tile - 1) / inner_m_tile;
  const int inner_num_n_tiles = inner_size / inner_n_tile;
  if (inner_num_t_tiles > max_groups_x ||
      inner_num_t_tiles * 128 > std::numeric_limits<int>::max() ||
      static_cast<uint32_t>(outer_size) > max_groups_y ||
      static_cast<uint32_t>(inner_num_n_tiles) > max_groups_z) {
    return cfg;
  }

  // Pass 2 tiling: `n_tile = t_tile * 4` packs 4 channels of `t_tile`
  // contiguous tokens with zero transpose, keeping `c_local` (`m * n * 4 B`)
  // and double-buffered `b_loc` (`2 * k * n * 2 B`) within 16 KiB.
  int outer_m_tile = 0;
  for (int cand : {64, 32, 16}) {
    if (outer_size % cand == 0) {
      outer_m_tile = cand;
      break;
    }
  }
  if (outer_m_tile == 0) {
    return cfg;
  }
  const int outer_k_tile = (outer_size % 32 == 0) ? 32 : 16;
  const int outer_t_tile =
      (outer_m_tile == 64 || (shape.w <= 128 && outer_m_tile == 32)) ? 16 : 32;
  const int outer_n_tile = outer_t_tile * 4;
  const int64_t outer_num_t_tiles =
      (static_cast<int64_t>(shape.w) + outer_t_tile - 1) / outer_t_tile;
  const int outer_num_m_tiles = outer_size / outer_m_tile;
  const int block_slices = inner_size / 4;
  if (outer_num_t_tiles > max_groups_x ||
      outer_num_t_tiles * 128 > std::numeric_limits<int>::max() ||
      static_cast<uint32_t>(block_slices) > max_groups_y ||
      static_cast<uint32_t>(outer_num_m_tiles) > max_groups_z) {
    return cfg;
  }

  cfg.supported = true;
  cfg.total_tokens = shape.w;
  cfg.inner_m_tile = inner_m_tile;
  cfg.inner_n_tile = inner_n_tile;
  cfg.inner_k_tile = inner_k_tile;
  cfg.inner_num_t_tiles = static_cast<int>(inner_num_t_tiles);
  cfg.inner_num_n_tiles = inner_num_n_tiles;
  cfg.outer_m_tile = outer_m_tile;
  cfg.outer_t_tile = outer_t_tile;
  cfg.outer_n_tile = outer_n_tile;
  cfg.outer_k_tile = outer_k_tile;
  cfg.outer_num_t_tiles = static_cast<int>(outer_num_t_tiles);
  cfg.outer_num_m_tiles = outer_num_m_tiles;
  return cfg;
}

// Pass 1 of the Apple10 Metal 4.0 NAX prefill rotation (`T = X @ R_in^T`).
// Uses `mpp::tensor_ops::matmul2d` (`execution_simdgroups<4>`, FP32
// cooperative accumulation) with coalesced 256-byte reads/writes along `x`,
// double-buffered threadgroup staging (1 barrier per K tile), and a single
// `<= 16 KiB` threadgroup scratch buffer shared between `a_loc` and `c_local`.
class KroneckerRotationAppleNaxInnerPrefillOp : public GPUOperation {
 public:
  KroneckerRotationAppleNaxInnerPrefillOp(int inner_size, int outer_size,
                                          const AppleNaxPrefillConfig& cfg,
                                          bool has_batch)
      : outer_size_(outer_size), cfg_(cfg) {
    tensor_to_grid_ = ::ml_drift::TensorToGrid::kCustom;
    work_group_size_ = int3(128, 1, 1);
    args_.AddInt("total_tokens", cfg.total_tokens);
    code_ = GenerateCode(inner_size, cfg, has_batch);
  }

  int3 GetGridSize() const override {
    return int3(128 * cfg_.inner_num_t_tiles, outer_size_,
                cfg_.inner_num_n_tiles);
  }

  std::vector<int3> GetPossibleKernelWorkGroups(
      TuningType, const GpuInfo&,
      const KernelInfo& kernel_info) const override {
    return FixedWorkGroupIfSupported(work_group_size_, kernel_info);
  }

 private:
  static std::string GenerateCode(int inner_size,
                                  const AppleNaxPrefillConfig& cfg,
                                  bool has_batch) {
    const int m_tile = cfg.inner_m_tile;
    const int n_tile = cfg.inner_n_tile;
    const int k_tile = cfg.inner_k_tile;
    const int k_slices = k_tile / 4;
    const int n_slices = n_tile / 4;
    const int block_slices = inner_size / 4;
    const int k_steps = inner_size / k_tile;
    const int slices_per_step = 128 / m_tile;
    const int load_steps = k_slices / slices_per_step;
    const int store_steps = n_slices / slices_per_step;
    const int t_shift = (m_tile == 32) ? 5 : 6;
    const int a_buf_elems = m_tile * k_tile;
    const int a_buf_x4 = m_tile * k_slices;
    const int smem_floats = m_tile * n_tile;
    const std::string batch_suffix = has_batch ? ", 0" : "";

    std::string c =
        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
        "MAIN_FUNCTION($0) {\n";
    absl::StrAppend(&c, "  threadgroup float smem[", smem_floats,
                    "] __attribute__((aligned(16)));\n");
    c += "  threadgroup half* a_loc = reinterpret_cast<threadgroup "
         "half*>(smem);\n";
    c += "  threadgroup half4* a_loc4 = reinterpret_cast<threadgroup "
         "half4*>(smem);\n";
    c += "  int tid = ucl::GetLocalId<0>();\n";
    absl::StrAppend(&c, "  int t_sub = tid & ", m_tile - 1, ";\n");
    absl::StrAppend(&c, "  int s_sub = tid >> ", t_shift, ";\n");
    absl::StrAppend(&c, "  int t_base = ucl::GetGroupId<0>() * ", m_tile,
                    ";\n");
    c += "  int r = ucl::GetGroupId<1>();\n";
    absl::StrAppend(&c, "  int row_slice = r * ", block_slices, ";\n");
    c += "  int x_out = t_base + t_sub;\n";
    c += "  int x_load = min(x_out, args.total_tokens - 1);\n";
    if (cfg.inner_num_n_tiles > 1) {
      absl::StrAppend(&c, "  int n_base = ucl::GetGroupId<2>() * ", n_tile,
                      ";\n");
    } else {
      c += "  int n_base = 0;\n";
    }
    c += "  device half* w_ptr = reinterpret_cast<device "
         "half*>(args.weights.GetPtr());\n";
    absl::StrAppend(&c, "  auto b_tensor = tensor(w_ptr, dextents<int, 2>(",
                    inner_size, ", ", inner_size, "));\n");
    c += "  auto b_tile = b_tensor.slice(n_base, 0);\n";
    absl::StrAppend(&c, "  auto a_tile_init = tensor(a_loc, dextents<int, 2>(",
                    k_tile, ", ", m_tile, "));\n");
    absl::StrAppend(
        &c,
        "  constexpr auto matmul_desc = mpp::tensor_ops::matmul2d_descriptor(",
        m_tile, ", ", n_tile, ", ", k_tile,
        ", false, false, false, "
        "mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n");
    c += "  mpp::tensor_ops::matmul2d<matmul_desc, execution_simdgroups<4>> "
         "matmul_op;\n";
    c += "  auto c_tile = matmul_op.get_destination_cooperative_tensor<"
         "decltype(a_tile_init), decltype(b_tile), float>();\n";
    c += "  #pragma unroll_full\n";
    c += "  for (uint16_t i = 0; i < c_tile.get_capacity(); ++i) {\n";
    c += "    if (c_tile.is_valid_element(i)) c_tile[i] = 0.0f;\n";
    c += "  }\n";
    absl::StrAppend(&c, "  for (int kp = 0; kp < ", k_steps, "; ++kp) {\n");
    absl::StrAppend(&c, "    int buf_off4 = (kp & 1) * ", a_buf_x4, ";\n");
    absl::StrAppend(&c, "    int k_slice = kp * ", k_slices, ";\n");
    for (int step = 0; step < load_steps; ++step) {
      absl::StrAppend(&c, "    {\n      int ks = ", step * slices_per_step,
                      " + s_sub;\n");
      absl::StrAppend(&c, "      a_loc4[buf_off4 + t_sub * ", k_slices,
                      " + ks] = ucl::Convert<half4>(args.src_tensor.Read("
                      "x_load, 0, row_slice + k_slice + ks",
                      batch_suffix, "));\n    }\n");
    }
    c += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    absl::StrAppend(&c, "    auto a_tile = tensor(a_loc + (kp & 1) * ",
                    a_buf_elems, ", dextents<int, 2>(", k_tile, ", ", m_tile,
                    "));\n");
    absl::StrAppend(&c, "    b_tile = b_tensor.slice(n_base, kp * ", k_tile,
                    ");\n");
    c += "    matmul_op.run(a_tile, b_tile, c_tile);\n";
    c += "  }\n";
    c += "  threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    absl::StrAppend(&c, "  auto c_local = tensor(smem, dextents<int, 2>(",
                    n_tile, ", ", m_tile, "));\n");
    c += "  c_tile.store(c_local);\n";
    c += "  threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    c += "  threadgroup float4* c_smem4 = reinterpret_cast<threadgroup "
         "float4*>(smem);\n";
    c += "  int out_slice_base = row_slice + (n_base >> 2);\n";
    c += "  if (x_out < args.total_tokens) {\n";
    for (int step = 0; step < store_steps; ++step) {
      absl::StrAppend(&c, "    {\n      int ns = ", step * slices_per_step,
                      " + s_sub;\n");
      absl::StrAppend(&c, "      float4 fv = c_smem4[t_sub * ", n_slices,
                      " + ns];\n");
      // `Write` takes a plain identifier: a linked elementwise operation
      // derives the name of its output variable from this argument.
      c += "      args.dst_tensor::type res = "
           "ucl::Convert<args.dst_tensor::type>(fv);\n";
      absl::StrAppend(&c,
                      "      args.dst_tensor.Write(res, x_out, 0, "
                      "out_slice_base + ns",
                      batch_suffix, ");\n    }\n");
    }
    c += "  }\n";
    c += "}\n";
    return c;
  }

  int outer_size_;
  AppleNaxPrefillConfig cfg_;
};

// Pass 2 of the Apple10 Metal 4.0 NAX prefill rotation (`Y = R_out @ T`).
// Each workgroup processes `outer_t_tile` contiguous tokens x `1` channel slice
// (`outer_n_tile = outer_t_tile * 4` columns, zero layout transpose) across
// `outer_m_tile` outer rows using `mpp::tensor_ops::matmul2d`
// (`execution_simdgroups<4>`, FP32 cooperative accumulation) with coalesced
// 128/256-byte reads/writes along `x` and a single `<= 16 KiB` scratch buffer.
class KroneckerRotationAppleNaxOuterPrefillOp : public GPUOperation {
 public:
  KroneckerRotationAppleNaxOuterPrefillOp(int inner_size, int outer_size,
                                          const AppleNaxPrefillConfig& cfg,
                                          bool has_batch)
      : block_slices_(inner_size / 4), cfg_(cfg) {
    tensor_to_grid_ = ::ml_drift::TensorToGrid::kCustom;
    work_group_size_ = int3(128, 1, 1);
    args_.AddInt("total_tokens", cfg.total_tokens);
    code_ = GenerateCode(inner_size, outer_size, cfg, has_batch);
  }

  int3 GetGridSize() const override {
    return int3(128 * cfg_.outer_num_t_tiles, block_slices_,
                cfg_.outer_num_m_tiles);
  }

  std::vector<int3> GetPossibleKernelWorkGroups(
      TuningType, const GpuInfo&,
      const KernelInfo& kernel_info) const override {
    return FixedWorkGroupIfSupported(work_group_size_, kernel_info);
  }

 private:
  static std::string GenerateCode(int inner_size, int outer_size,
                                  const AppleNaxPrefillConfig& cfg,
                                  bool has_batch) {
    const int m_tile = cfg.outer_m_tile;
    const int t_tile = cfg.outer_t_tile;
    const int n_tile = cfg.outer_n_tile;
    const int k_tile = cfg.outer_k_tile;
    const int block_slices = inner_size / 4;
    const int k_steps = outer_size / k_tile;
    const int rows_per_step = 128 / t_tile;
    const int load_steps = k_tile / rows_per_step;
    const int store_steps = m_tile / rows_per_step;
    const int t_shift = (t_tile == 16) ? 4 : 5;
    const int b_buf_elems = k_tile * n_tile;
    const int b_buf_x4 = k_tile * t_tile;
    const int smem_floats = m_tile * n_tile;
    const std::string batch_suffix = has_batch ? ", 0" : "";

    std::string c =
        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
        "MAIN_FUNCTION($0) {\n";
    absl::StrAppend(&c, "  threadgroup float smem[", smem_floats,
                    "] __attribute__((aligned(16)));\n");
    c += "  threadgroup half* b_loc = reinterpret_cast<threadgroup "
         "half*>(smem);\n";
    c += "  threadgroup half4* b_loc4 = reinterpret_cast<threadgroup "
         "half4*>(smem);\n";
    c += "  int tid = ucl::GetLocalId<0>();\n";
    absl::StrAppend(&c, "  int t_sub = tid & ", t_tile - 1, ";\n");
    absl::StrAppend(&c, "  int r_sub = tid >> ", t_shift, ";\n");
    absl::StrAppend(&c, "  int t_base = ucl::GetGroupId<0>() * ", t_tile,
                    ";\n");
    c += "  int s_col = ucl::GetGroupId<1>();\n";
    c += "  int x_out = t_base + t_sub;\n";
    c += "  int x_load = min(x_out, args.total_tokens - 1);\n";
    if (cfg.outer_num_m_tiles > 1) {
      absl::StrAppend(&c, "  int m_base = ucl::GetGroupId<2>() * ", m_tile,
                      ";\n");
    } else {
      c += "  int m_base = 0;\n";
    }
    c += "  device half* w_ptr = reinterpret_cast<device "
         "half*>(args.weights.GetPtr());\n";
    absl::StrAppend(&c, "  auto a_tensor = tensor(w_ptr, dextents<int, 2>(",
                    outer_size, ", ", outer_size, "));\n");
    c += "  auto a_tile = a_tensor.slice(0, m_base);\n";
    absl::StrAppend(&c, "  auto b_tile_init = tensor(b_loc, dextents<int, 2>(",
                    n_tile, ", ", k_tile, "));\n");
    absl::StrAppend(
        &c,
        "  constexpr auto matmul_desc = mpp::tensor_ops::matmul2d_descriptor(",
        m_tile, ", ", n_tile, ", ", k_tile,
        ", false, false, false, "
        "mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n");
    c += "  mpp::tensor_ops::matmul2d<matmul_desc, execution_simdgroups<4>> "
         "matmul_op;\n";
    c += "  auto c_tile = matmul_op.get_destination_cooperative_tensor<"
         "decltype(a_tile), decltype(b_tile_init), float>();\n";
    c += "  #pragma unroll_full\n";
    c += "  for (uint16_t i = 0; i < c_tile.get_capacity(); ++i) {\n";
    c += "    if (c_tile.is_valid_element(i)) c_tile[i] = 0.0f;\n";
    c += "  }\n";
    absl::StrAppend(&c, "  for (int kp = 0; kp < ", k_steps, "; ++kp) {\n");
    absl::StrAppend(&c, "    int buf_off4 = (kp & 1) * ", b_buf_x4, ";\n");
    absl::StrAppend(&c, "    int j_base = kp * ", k_tile, ";\n");
    for (int step = 0; step < load_steps; ++step) {
      absl::StrAppend(&c, "    {\n      int jj = ", step * rows_per_step,
                      " + r_sub;\n");
      absl::StrAppend(&c, "      int s_load = (j_base + jj) * ", block_slices,
                      " + s_col;\n");
      absl::StrAppend(&c, "      b_loc4[buf_off4 + jj * ", t_tile,
                      " + t_sub] = ucl::Convert<half4>(args.src_tensor.Read("
                      "x_load, 0, s_load",
                      batch_suffix, "));\n    }\n");
    }
    c += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    c += "    a_tile = a_tensor.slice(j_base, m_base);\n";
    absl::StrAppend(&c, "    auto b_tile = tensor(b_loc + (kp & 1) * ",
                    b_buf_elems, ", dextents<int, 2>(", n_tile, ", ", k_tile,
                    "));\n");
    c += "    matmul_op.run(a_tile, b_tile, c_tile);\n";
    c += "  }\n";
    c += "  threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    absl::StrAppend(&c, "  auto c_local = tensor(smem, dextents<int, 2>(",
                    n_tile, ", ", m_tile, "));\n");
    c += "  c_tile.store(c_local);\n";
    c += "  threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    c += "  threadgroup float4* c_smem4 = reinterpret_cast<threadgroup "
         "float4*>(smem);\n";
    c += "  if (x_out < args.total_tokens) {\n";
    for (int step = 0; step < store_steps; ++step) {
      absl::StrAppend(&c, "    {\n      int rr = ", step * rows_per_step,
                      " + r_sub;\n");
      absl::StrAppend(&c, "      float4 fv = c_smem4[rr * ", t_tile,
                      " + t_sub];\n");
      // `Write` takes a plain identifier: a linked elementwise operation
      // derives the name of its output variable from this argument.
      c += "      args.dst_tensor::type res = "
           "ucl::Convert<args.dst_tensor::type>(fv);\n";
      absl::StrAppend(&c,
                      "      args.dst_tensor.Write(res, x_out, 0, "
                      "(m_base + rr) * ",
                      block_slices, " + s_col", batch_suffix, ");\n    }\n");
    }
    c += "  }\n";
    c += "}\n";
    return c;
  }

  int block_slices_;
  AppleNaxPrefillConfig cfg_;
};

struct AppleMmaPrefillConfig {
  bool supported = false;
  int total_tokens = 0;
  // Pass 1 (inner rotation): T_TILE = 32 contiguous tokens, 4 warps = 128
  // threads.
  int inner_d_tile = 0;
  int inner_warp_t = 0;
  int inner_warp_n = 0;
  int inner_num_d_tiles = 0;
  int inner_num_t_tiles = 0;
  // Pass 2 (outer rotation): T_TILE = 16 contiguous tokens x 1 slice (64 cols).
  int outer_m_tile = 0;
  int outer_m_per_warp = 0;
  int outer_num_warps = 0;
  int outer_num_m_tiles = 0;
  int outer_num_t_tiles = 0;
};

AppleMmaPrefillConfig ChooseAppleMmaPrefillConfig(
    const TensorDescriptor& src_desc, const BHWC& shape, int inner_size,
    int outer_size, const GpuInfo& gpu_info) {
  AppleMmaPrefillConfig cfg;
  if (!gpu_info.IsApple() || !gpu_info.IsApiMetal() ||
      !gpu_info.apple_info.IsSIMDMatMulSupported() ||
      !gpu_info.metal_info.IsSIMDMatMulSupported()) {
    return cfg;
  }
  if (!IsAppleCoalescedPrefillShapeEligible(src_desc, shape, inner_size,
                                            outer_size)) {
    return cfg;
  }
  const uint64_t inner_weight_bytes =
      static_cast<uint64_t>(inner_size) * inner_size * sizeof(::ml_drift::half);
  const uint64_t outer_weight_bytes =
      static_cast<uint64_t>(outer_size) * outer_size * sizeof(::ml_drift::half);
  const uint64_t max_weight_bytes =
      gpu_info.metal_info.buffer_max_size > 0
          ? std::min<uint64_t>(gpu_info.metal_info.buffer_max_size,
                               std::numeric_limits<int>::max())
          : static_cast<uint64_t>(std::numeric_limits<int>::max());
  if (inner_weight_bytes > max_weight_bytes ||
      outer_weight_bytes > max_weight_bytes) {
    return cfg;
  }

  const int max_wg_x = SafeLimit(gpu_info.GetMaxWorkGroupSizeForX(), 256);
  const int max_wg_total = SafeLimit(gpu_info.GetMaxWorkGroupTotalSize(), 256);
  const uint32_t max_groups_x =
      SafeGroupLimit(gpu_info.GetMaxWorkGroupsCountForX(), 65535u);
  const uint32_t max_groups_y =
      SafeGroupLimit(gpu_info.GetMaxWorkGroupsCountForY(), 65535u);
  const uint32_t max_groups_z =
      SafeGroupLimit(gpu_info.GetMaxWorkGroupsCountForZ(), 65535u);
  const int max_warps = std::min(max_wg_x, max_wg_total) / 32;
  if (max_warps < 4) {
    return cfg;
  }

  // Pass 1 tiling: prefer `inner_d_tile == inner_size` (up to 128) so every
  // element of `src` is read once.
  int inner_d_tile = 0;
  for (int cand : {128, 64, 32, 16}) {
    if (inner_size % cand == 0) {
      inner_d_tile = cand;
      break;
    }
  }
  if (inner_d_tile == 0) {
    return cfg;
  }
  const int inner_warp_t = (inner_d_tile >= 32) ? 2 : 4;
  const int inner_warp_n = (inner_d_tile >= 32) ? 2 : 1;
  const int inner_num_d_tiles = inner_size / inner_d_tile;
  const int64_t inner_num_t_tiles = (static_cast<int64_t>(shape.w) + 31) / 32;
  if (inner_num_t_tiles > max_groups_x ||
      inner_num_t_tiles * 128 > std::numeric_limits<int>::max() ||
      static_cast<uint32_t>(outer_size) > max_groups_y ||
      static_cast<uint32_t>(inner_num_d_tiles) > max_groups_z) {
    return cfg;
  }

  // Pass 2 tiling: prefer `outer_m_tile == outer_size` (up to 128) so every
  // intermediate element is read once.
  const int outer_m_per_warp = (outer_size <= 32) ? 8 : 16;
  const int outer_max_warps = std::min(8, max_warps);
  int outer_m_tile = 0;
  if (outer_size % outer_m_per_warp == 0 &&
      outer_size / outer_m_per_warp <= outer_max_warps) {
    outer_m_tile = outer_size;
  } else {
    for (int cand : {128, 64, 32, 16}) {
      if (outer_size % cand == 0 && cand % outer_m_per_warp == 0 &&
          cand / outer_m_per_warp <= outer_max_warps) {
        outer_m_tile = cand;
        break;
      }
    }
  }
  if (outer_m_tile == 0) {
    return cfg;
  }
  const int outer_num_warps = outer_m_tile / outer_m_per_warp;
  const int outer_num_m_tiles = outer_size / outer_m_tile;
  const int64_t outer_num_t_tiles = (static_cast<int64_t>(shape.w) + 15) / 16;
  const int block_slices = inner_size / 4;
  const int outer_smem_elems = std::max(2 * 16 * 72, outer_num_warps * 8 * 72);
  if (outer_smem_elems * 2 > kMaxAppleMmaSmemBytes ||
      outer_num_t_tiles > max_groups_x ||
      outer_num_t_tiles * 32 * outer_num_warps >
          std::numeric_limits<int>::max() ||
      static_cast<uint32_t>(block_slices) > max_groups_y ||
      static_cast<uint32_t>(outer_num_m_tiles) > max_groups_z) {
    return cfg;
  }

  cfg.supported = true;
  cfg.total_tokens = shape.w;
  cfg.inner_d_tile = inner_d_tile;
  cfg.inner_warp_t = inner_warp_t;
  cfg.inner_warp_n = inner_warp_n;
  cfg.inner_num_d_tiles = inner_num_d_tiles;
  cfg.inner_num_t_tiles = static_cast<int>(inner_num_t_tiles);
  cfg.outer_m_tile = outer_m_tile;
  cfg.outer_m_per_warp = outer_m_per_warp;
  cfg.outer_num_warps = outer_num_warps;
  cfg.outer_num_m_tiles = outer_num_m_tiles;
  cfg.outer_num_t_tiles = static_cast<int>(outer_num_t_tiles);
  return cfg;
}

// Pass 1 of the coalesced Apple Metal MMA prefill rotation (`T = X @ R_in^T`).
// Each 128-thread workgroup processes `32` contiguous tokens (`x`) for one
// outer block `r` and `inner_d_tile` output columns:
//   - All 4 warps load `[32 tokens, 16 channels]` (`4` slices x `32` tokens)
//     as 100%-coalesced 256-byte transactions into double-buffered
//     bank-conflict-free `X_smem[2][32 * 24]` (3 KiB total, 1 barrier per
//     `kp` step).
//   - Each warp multiplies its `(32 / warp_t) x (d_tile / warp_n)` tile with
//     `simdgroup_matrix<half, 8, 8>` (FP32 accumulation) reusing
//     `MakeAppleMmaInnerWeights`.
//   - Outputs are staged per-warp through `X_smem` (only `SubGroup` barriers)
//     and written back as 100%-coalesced 128-byte stores along `x`.
class KroneckerRotationAppleMmaInnerPrefillOp : public GPUOperation {
 public:
  KroneckerRotationAppleMmaInnerPrefillOp(int inner_size, int outer_size,
                                          const AppleMmaPrefillConfig& cfg,
                                          bool has_batch)
      : outer_size_(outer_size), cfg_(cfg) {
    tensor_to_grid_ = ::ml_drift::TensorToGrid::kCustom;
    work_group_size_ = int3(128, 1, 1);
    args_.AddInt("total_tokens", cfg.total_tokens);
    code_ = GenerateCode(inner_size, cfg, has_batch);
  }

  int3 GetGridSize() const override {
    return int3(128 * cfg_.inner_num_t_tiles, outer_size_,
                cfg_.inner_num_d_tiles);
  }

  std::vector<int3> GetPossibleKernelWorkGroups(
      TuningType, const GpuInfo&,
      const KernelInfo& kernel_info) const override {
    return FixedWorkGroupIfSupported(work_group_size_, kernel_info);
  }

 private:
  static std::string GenerateCode(int inner_size,
                                  const AppleMmaPrefillConfig& cfg,
                                  bool has_batch) {
    constexpr int kLdx = 24;
    constexpr int kBufElems = 32 * kLdx;
    constexpr int kSmemElems = 2 * kBufElems;
    const int block_slices = inner_size / 4;
    const int k_pairs = inner_size / 16;
    const int mt_per_warp = (32 / cfg.inner_warp_t) / 8;
    const int nt_per_warp = (cfg.inner_d_tile / cfg.inner_warp_n) / 8;
    const int warp_out_elems = mt_per_warp * 8 * kLdx;
    const std::string batch_suffix = has_batch ? ", 0" : "";

    std::string c = absl::StrCat(kAppleMmaHelperCode, "MAIN_FUNCTION($0) {\n");
    absl::StrAppend(&c, "  __local half X_smem[", kSmemElems, "];\n");
    c += "  int tid = ucl::GetLocalId<0>();\n";
    c += "  int sg_id = tid >> 5;\n";
    c += "  int lane_id = tid & 31;\n";
    c += "  int qid = lane_id >> 2;\n";
    c += "  int sm = (qid & 4) + ((lane_id >> 1) & 3);\n";
    c += "  int sn = ((qid & 2) << 1) + ((lane_id & 1) << 1);\n";
    c += "  int t_base = ucl::GetGroupId<0>() * 32;\n";
    c += "  int r = ucl::GetGroupId<1>();\n";
    absl::StrAppend(&c, "  int row_slice = r * ", block_slices, ";\n");
    c += "  int x_load = min(t_base + lane_id, args.total_tokens - 1);\n";
    if (cfg.inner_warp_n == 2) {
      c += "  int wt = sg_id >> 1;\n";
      c += "  int wn = sg_id & 1;\n";
    } else {
      c += "  int wt = sg_id;\n";
      c += "  int wn = 0;\n";
    }
    absl::StrAppend(&c, "  int t_warp = wt * ", mt_per_warp * 8, ";\n");
    if (cfg.inner_num_d_tiles > 1) {
      absl::StrAppend(&c, "  int n_tile_base = ucl::GetGroupId<2>() * ",
                      cfg.inner_d_tile / 8, " + wn * ", nt_per_warp, ";\n");
    } else {
      absl::StrAppend(&c, "  int n_tile_base = wn * ", nt_per_warp, ";\n");
    }

    for (int mi = 0; mi < mt_per_warp; ++mi) {
      for (int ni = 0; ni < nt_per_warp; ++ni) {
        absl::StrAppend(&c, "  float2 acc_", mi, "_", ni, " = float2(0.0f);\n");
      }
    }
    if (k_pairs <= 8) {
      c += "  #pragma unroll\n";
    }
    absl::StrAppend(&c, "  for (int kp = 0; kp < ", k_pairs, "; ++kp) {\n");
    absl::StrAppend(&c, "    int buf_off = (kp & 1) * ", kBufElems, ";\n");
    c += "    int s_load = row_slice + kp * 4 + sg_id;\n";
    absl::StrAppend(
        &c,
        "    *reinterpret_cast<__local half4*>(&X_smem[buf_off + lane_id * ",
        kLdx, " + sg_id * 4]) = ucl::Convert<half4>(args.src_tensor.Read(",
        "x_load, 0, s_load", batch_suffix, "));\n");
    c += "    ucl::SyncThreads<WorkGroup, Local>();\n";
    c += "    int bx = kp * 32 + lane_id;\n";
    for (int mi = 0; mi < mt_per_warp; ++mi) {
      absl::StrAppend(&c, "    int a_off", mi, " = buf_off + (t_warp + ",
                      mi * 8, " + sm) * ", kLdx, " + sn;\n");
      absl::StrAppend(&c, "    half2 a", mi,
                      "_k0 = *reinterpret_cast<const __local half2*>"
                      "(&X_smem[a_off",
                      mi, "]);\n");
      absl::StrAppend(&c, "    half2 a", mi,
                      "_k1 = *reinterpret_cast<const __local half2*>"
                      "(&X_smem[a_off",
                      mi, " + 8]);\n");
    }
    for (int ni = 0; ni < nt_per_warp; ++ni) {
      c += "    {\n";
      absl::StrAppend(&c,
                      "      half4 b01 = ucl::Convert<half4>("
                      "args.inner_weights.Read(bx, n_tile_base + ",
                      ni, ", 0));\n");
      for (int mi = 0; mi < mt_per_warp; ++mi) {
        absl::StrAppend(&c, "      acc_", mi, "_", ni, " = mma_f16_f32_8x8(a",
                        mi, "_k0, b01.xy, acc_", mi, "_", ni, ");\n");
        absl::StrAppend(&c, "      acc_", mi, "_", ni, " = mma_f16_f32_8x8(a",
                        mi, "_k1, b01.zw, acc_", mi, "_", ni, ");\n");
      }
      c += "    }\n";
    }
    c += "  }\n";

    // Reuse `X_smem` as disjoint per-warp staging buffers for coalesced writes.
    c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
    absl::StrAppend(&c, "  __local half* out_smem = &X_smem[sg_id * ",
                    warp_out_elems, "];\n");
    c += "  int out_slice_base = row_slice + n_tile_base * 2;\n";
    if (mt_per_warp == 2) {
      c += "  int t_out_local = lane_id & 15;\n";
      c += "  int s_half = lane_id >> 4;\n";
      c += "  int x_out = t_base + t_warp + t_out_local;\n";
      for (int np = 0; np < nt_per_warp / 2; ++np) {
        for (int mi = 0; mi < 2; ++mi) {
          absl::StrAppend(&c,
                          "  *reinterpret_cast<__local half2*>"
                          "(&out_smem[(",
                          mi * 8, " + sm) * ", kLdx, " + sn]) = half2(acc_", mi,
                          "_", 2 * np, ");\n");
          absl::StrAppend(&c,
                          "  *reinterpret_cast<__local half2*>"
                          "(&out_smem[(",
                          mi * 8, " + sm) * ", kLdx, " + 8 + sn]) = half2(acc_",
                          mi, "_", 2 * np + 1, ");\n");
        }
        c += "  ucl::SyncThreads<SubGroup, Local>();\n";
        for (int p = 0; p < 2; ++p) {
          absl::StrAppend(&c, "  {\n    int s_local = ", p * 2, " + s_half;\n");
          absl::StrAppend(&c,
                          "    half4 out_v = *reinterpret_cast<const __local "
                          "half4*>(&out_smem[t_out_local * ",
                          kLdx, " + s_local * 4]);\n");
          c += "    if (x_out < args.total_tokens) {\n";
          // `Write` takes a plain identifier: a linked elementwise operation
          // derives the name of its output variable from this argument.
          c += "      args.dst_tensor::type res = "
               "ucl::Convert<args.dst_tensor::type>(out_v);\n";
          absl::StrAppend(&c,
                          "      args.dst_tensor.Write(res, x_out, 0, "
                          "out_slice_base + ",
                          np * 4, " + s_local", batch_suffix, ");\n");
          c += "    }\n  }\n";
        }
        if (np + 1 < nt_per_warp / 2) {
          c += "  ucl::SyncThreads<SubGroup, Local>();\n";
        }
      }
    } else {
      c += "  int t_out_local = lane_id & 7;\n";
      c += "  int s_local = lane_id >> 3;\n";
      c += "  int x_out = t_base + t_warp + t_out_local;\n";
      absl::StrAppend(&c,
                      "  *reinterpret_cast<__local half2*>"
                      "(&out_smem[sm * ",
                      kLdx, " + sn]) = half2(acc_0_0);\n");
      absl::StrAppend(&c,
                      "  *reinterpret_cast<__local half2*>"
                      "(&out_smem[sm * ",
                      kLdx, " + 8 + sn]) = half2(acc_0_1);\n");
      c += "  ucl::SyncThreads<SubGroup, Local>();\n";
      absl::StrAppend(&c,
                      "  half4 out_v = *reinterpret_cast<const __local half4*>"
                      "(&out_smem[t_out_local * ",
                      kLdx, " + s_local * 4]);\n");
      c += "  if (x_out < args.total_tokens) {\n";
      c += "    args.dst_tensor::type res = "
           "ucl::Convert<args.dst_tensor::type>(out_v);\n";
      absl::StrAppend(&c,
                      "    args.dst_tensor.Write(res, x_out, 0, "
                      "out_slice_base + s_local",
                      batch_suffix, ");\n");
      c += "  }\n";
    }
    c += "}\n";
    return c;
  }

  int outer_size_;
  AppleMmaPrefillConfig cfg_;
};

// Pass 2 of the coalesced Apple Metal MMA prefill rotation (`Y = R_out @ T`).
// Each workgroup processes `16` contiguous tokens (`x`) x `1` channel slice
// (`4` channels = `64` independent columns = `8` MMA N-tiles) across
// `outer_m_tile` outer rows:
//   - Half-warps load `16` contiguous `half4`s per outer row (`128`-byte
//     coalesced cache-line reads) directly into double-buffered
//     bank-conflict-free `T_smem[2][16 * 72]` with zero layout transpose.
//   - Each warp multiplies its `outer_m_per_warp` rows with
//     `simdgroup_matrix<half, 8, 8>` (FP32 accumulation) reusing
//     `MakeAppleMmaOuterWeights`.
//   - Outputs are staged 8 rows at a time per warp through `T_smem` (only
//     `SubGroup` barriers) and written back as 100%-coalesced 128-byte stores
//     along `x`.
class KroneckerRotationAppleMmaOuterPrefillOp : public GPUOperation {
 public:
  KroneckerRotationAppleMmaOuterPrefillOp(int inner_size, int outer_size,
                                          const AppleMmaPrefillConfig& cfg,
                                          bool has_batch)
      : block_slices_(inner_size / 4), cfg_(cfg) {
    tensor_to_grid_ = ::ml_drift::TensorToGrid::kCustom;
    work_group_size_ = int3(32 * cfg.outer_num_warps, 1, 1);
    args_.AddInt("total_tokens", cfg.total_tokens);
    code_ = GenerateCode(inner_size, outer_size, cfg, has_batch);
  }

  int3 GetGridSize() const override {
    return int3(32 * cfg_.outer_num_warps * cfg_.outer_num_t_tiles,
                block_slices_, cfg_.outer_num_m_tiles);
  }

  std::vector<int3> GetPossibleKernelWorkGroups(
      TuningType, const GpuInfo&,
      const KernelInfo& kernel_info) const override {
    return FixedWorkGroupIfSupported(work_group_size_, kernel_info);
  }

 private:
  static std::string GenerateCode(int inner_size, int outer_size,
                                  const AppleMmaPrefillConfig& cfg,
                                  bool has_batch) {
    constexpr int kLdt = 72;
    constexpr int kBufElems = 16 * kLdt;
    constexpr int kWarpOutElems = 8 * kLdt;
    const int smem_elems =
        std::max(2 * kBufElems, cfg.outer_num_warps * kWarpOutElems);
    const int block_slices = inner_size / 4;
    const int j_pairs = outer_size / 16;
    const int mt_per_warp = cfg.outer_m_per_warp / 8;
    const int rows_per_step = cfg.outer_num_warps * 2;
    const int load_steps = (16 + rows_per_step - 1) / rows_per_step;
    const bool need_row_guard = (16 % rows_per_step != 0);
    const std::string batch_suffix = has_batch ? ", 0" : "";
    const std::string wg_sync = (cfg.outer_num_warps == 1)
                                    ? "ucl::SyncThreads<SubGroup, Local>();\n"
                                    : "ucl::SyncThreads<WorkGroup, Local>();\n";

    std::string c = absl::StrCat(kAppleMmaHelperCode, "MAIN_FUNCTION($0) {\n");
    absl::StrAppend(&c, "  __local half T_smem[", smem_elems, "];\n");
    c += "  int tid = ucl::GetLocalId<0>();\n";
    c += "  int sg_id = tid >> 5;\n";
    c += "  int lane_id = tid & 31;\n";
    c += "  int qid = lane_id >> 2;\n";
    c += "  int sm = (qid & 4) + ((lane_id >> 1) & 3);\n";
    c += "  int sn = ((qid & 2) << 1) + ((lane_id & 1) << 1);\n";
    c += "  int t_local = lane_id & 15;\n";
    c += "  int r_sub = lane_id >> 4;\n";
    c += "  int t_base = ucl::GetGroupId<0>() * 16;\n";
    c += "  int s_col = ucl::GetGroupId<1>();\n";
    c += "  int x_load = min(t_base + t_local, args.total_tokens - 1);\n";
    if (cfg.outer_num_m_tiles > 1) {
      absl::StrAppend(&c, "  int m_tile_base = ucl::GetGroupId<2>() * ",
                      cfg.outer_m_tile / 8, " + sg_id * ", mt_per_warp, ";\n");
    } else {
      absl::StrAppend(&c, "  int m_tile_base = sg_id * ", mt_per_warp, ";\n");
    }

    for (int mi = 0; mi < mt_per_warp; ++mi) {
      for (int ni = 0; ni < 8; ++ni) {
        absl::StrAppend(&c, "  float2 acc_", mi, "_", ni, " = float2(0.0f);\n");
      }
    }
    if (j_pairs <= 8) {
      c += "  #pragma unroll\n";
    }
    absl::StrAppend(&c, "  for (int jp = 0; jp < ", j_pairs, "; ++jp) {\n");
    absl::StrAppend(&c, "    int buf_off = (jp & 1) * ", kBufElems, ";\n");
    for (int step = 0; step < load_steps; ++step) {
      c += "    {\n";
      absl::StrAppend(&c, "      int r_in_jp = ", step * rows_per_step,
                      " + sg_id * 2 + r_sub;\n");
      if (need_row_guard) {
        c += "      if (r_in_jp < 16) {\n";
      }
      const std::string ind = need_row_guard ? "        " : "      ";
      absl::StrAppend(&c, ind, "int s_load = (jp * 16 + r_in_jp) * ",
                      block_slices, " + s_col;\n");
      absl::StrAppend(
          &c, ind, "*reinterpret_cast<__local half4*>(&T_smem[buf_off + ",
          "r_in_jp * ", kLdt,
          " + t_local * 4]) = ucl::Convert<half4>(args.src_tensor.Read(",
          "x_load, 0, s_load", batch_suffix, "));\n");
      if (need_row_guard) {
        c += "      }\n";
      }
      c += "    }\n";
    }
    absl::StrAppend(&c, "    ", wg_sync);
    c += "    int ax = jp * 32 + lane_id;\n";
    for (int mi = 0; mi < mt_per_warp; ++mi) {
      absl::StrAppend(&c, "    half4 a2_", mi,
                      " = ucl::Convert<half4>(args.outer_weights.Read(ax, "
                      "m_tile_base + ",
                      mi, ", 0));\n");
    }
    absl::StrAppend(&c, "    int t0_off = buf_off + sm * ", kLdt, " + sn;\n");
    absl::StrAppend(&c, "    int t1_off = buf_off + (8 + sm) * ", kLdt,
                    " + sn;\n");
    for (int ni = 0; ni < 8; ++ni) {
      c += "    {\n";
      absl::StrAppend(&c,
                      "      half2 t0 = *reinterpret_cast<const __local "
                      "half2*>(&T_smem[t0_off + ",
                      ni * 8, "]);\n");
      absl::StrAppend(&c,
                      "      half2 t1 = *reinterpret_cast<const __local "
                      "half2*>(&T_smem[t1_off + ",
                      ni * 8, "]);\n");
      for (int mi = 0; mi < mt_per_warp; ++mi) {
        absl::StrAppend(&c, "      acc_", mi, "_", ni, " = mma_f16_f32_8x8(a2_",
                        mi, ".xy, t0, acc_", mi, "_", ni, ");\n");
        absl::StrAppend(&c, "      acc_", mi, "_", ni, " = mma_f16_f32_8x8(a2_",
                        mi, ".zw, t1, acc_", mi, "_", ni, ");\n");
      }
      c += "    }\n";
    }
    c += "  }\n";

    // Reuse `T_smem` as disjoint per-warp staging buffers for coalesced writes.
    absl::StrAppend(&c, "  ", wg_sync);
    absl::StrAppend(&c, "  __local half* out_smem = &T_smem[sg_id * ",
                    kWarpOutElems, "];\n");
    c += "  int x_out = t_base + t_local;\n";
    for (int mi = 0; mi < mt_per_warp; ++mi) {
      for (int ni = 0; ni < 8; ++ni) {
        absl::StrAppend(&c,
                        "  *reinterpret_cast<__local half2*>"
                        "(&out_smem[sm * ",
                        kLdt, " + ", ni * 8, " + sn]) = half2(acc_", mi, "_",
                        ni, ");\n");
      }
      c += "  ucl::SyncThreads<SubGroup, Local>();\n";
      absl::StrAppend(&c, "  {\n    int out_row_base = (m_tile_base + ", mi,
                      ") * 8;\n");
      for (int step = 0; step < 4; ++step) {
        absl::StrAppend(&c, "    {\n      int r_local = ", step * 2,
                        " + r_sub;\n");
        absl::StrAppend(&c,
                        "      half4 out_v = *reinterpret_cast<const __local "
                        "half4*>(&out_smem[r_local * ",
                        kLdt, " + t_local * 4]);\n");
        c += "      if (x_out < args.total_tokens) {\n";
        // `Write` takes a plain identifier: a linked elementwise operation
        // derives the name of its output variable from this argument.
        c += "        args.dst_tensor::type res = "
             "ucl::Convert<args.dst_tensor::type>(out_v);\n";
        absl::StrAppend(&c,
                        "        args.dst_tensor.Write(res, x_out, 0, "
                        "(out_row_base + r_local) * ",
                        block_slices, " + s_col", batch_suffix, ");\n");
        c += "      }\n    }\n";
      }
      c += "  }\n";
      if (mi + 1 < mt_per_warp) {
        c += "  ucl::SyncThreads<SubGroup, Local>();\n";
      }
    }
    c += "}\n";
    return c;
  }

  int block_slices_;
  AppleMmaPrefillConfig cfg_;
};

struct FusedKernelConfig {
  bool supported = false;
  int slices_per_wg = 1;
  int tokens_per_wg = 1;
  int num_slice_groups = 0;
  int num_token_tiles = 0;
};

FusedKernelConfig ChooseFusedKernelConfig(const BHWC& shape, int inner_size,
                                          int outer_size,
                                          const GpuInfo& gpu_info) {
  FusedKernelConfig cfg;
  const int max_wg_x = SafeLimit(gpu_info.GetMaxWorkGroupSizeForX(), 256);
  const int max_wg_y = SafeLimit(gpu_info.GetMaxWorkGroupSizeForY(), 256);
  const int max_wg_total = SafeLimit(gpu_info.GetMaxWorkGroupTotalSize(), 256);
  const uint32_t max_groups_x =
      SafeGroupLimit(gpu_info.GetMaxWorkGroupsCountForX(), 65535u);
  const uint32_t max_groups_y =
      SafeGroupLimit(gpu_info.GetMaxWorkGroupsCountForY(), 65535u);

  const int block_slices = inner_size / 4;
  if (outer_size < 4 || outer_size % 4 != 0 ||
      outer_size > kMaxFusedOuterSize || outer_size > max_wg_x ||
      outer_size > max_wg_total || outer_size * 16 > kMaxFusedSmemBytes) {
    return cfg;
  }

  // Pack multiple output column slices into one workgroup when `outer_size` is
  // smaller than a 32-lane SIMDgroup (e.g., `outer_size == 16`), so we do not
  // waste half a SIMDgroup.
  int slices_per_wg = 1;
  while (outer_size * slices_per_wg < 32 &&
         block_slices % (slices_per_wg * 2) == 0 &&
         slices_per_wg * 2 <= max_wg_y &&
         outer_size * (slices_per_wg * 2) <= max_wg_total &&
         slices_per_wg * 2 * outer_size * 16 <= kMaxFusedSmemBytes) {
    slices_per_wg *= 2;
  }

  const int64_t total_tokens_64 =
      static_cast<int64_t>(shape.b) * shape.h * shape.w;
  if (total_tokens_64 <= 0 ||
      total_tokens_64 > std::numeric_limits<int>::max()) {
    return cfg;
  }
  const int total_tokens = static_cast<int>(total_tokens_64);
  const int max_tokens_by_smem =
      kMaxFusedSmemBytes / (slices_per_wg * outer_size * 16);
  const int tokens_per_wg =
      ChooseTokensPerTile(total_tokens, max_tokens_by_smem);

  const int num_slice_groups =
      (block_slices + slices_per_wg - 1) / slices_per_wg;
  const int num_token_tiles =
      (total_tokens + tokens_per_wg - 1) / tokens_per_wg;
  if (static_cast<uint32_t>(num_slice_groups) > max_groups_x ||
      static_cast<uint32_t>(num_token_tiles) > max_groups_y) {
    return cfg;
  }

  cfg.supported = true;
  cfg.slices_per_wg = slices_per_wg;
  cfg.tokens_per_wg = tokens_per_wg;
  cfg.num_slice_groups = num_slice_groups;
  cfg.num_token_tiles = num_token_tiles;
  return cfg;
}

// Single-dispatch fused 2-stage Kronecker rotation:
//   Y = rot_outer @ (X @ rot_inner^T)
//
// Each workgroup computes `slices_per_wg` output column slices across ALL
// `outer_size` outer blocks for a tile of `tokens_per_wg` tokens:
//   - `local_id<0>` = `tid_r` in `[0, outer_size)`
//   - `local_id<1>` = `tid_s` in `[0, slices_per_wg)`
//   - `group_id<0>` = `slice_group` in `[0, num_slice_groups)`
//   - `group_id<1>` = `token_tile` in `[0, num_token_tiles)`
//
// Stage 1 accumulates `T[k, tid_r, s_out]` in FP32 while uniformly broadcasting
// `inner_weights` across all `outer_size` threads and reusing each weight read
// across all `tokens_per_wg` tokens, then writes `T` to `__local float4 smem`.
// After one workgroup barrier (in unconditionally uniform control flow for
// WebGPU WGSL), Stage 2 reads `outer_weights` coalesced across `tid_r` and
// broadcasts `smem` with zero bank conflicts, writing `dst` directly in its
// original `[..., C]` shape.
class KroneckerRotationFusedOp : public GPUOperation {
 public:
  KroneckerRotationFusedOp(const BHWC& shape, int inner_size, int outer_size,
                           const FusedKernelConfig& cfg, bool has_batch)
      : outer_size_(outer_size), cfg_(cfg) {
    tensor_to_grid_ = ::ml_drift::TensorToGrid::kCustom;
    work_group_size_ = int3(outer_size, cfg.slices_per_wg, 1);

    const int total_tokens = shape.b * shape.h * shape.w;
    args_.AddInt("total_tokens", total_tokens);
    if (!(shape.b == 1 && shape.h == 1)) {
      args_.AddInt("src_w", shape.w);
    }
    if (shape.b > 1) {
      args_.AddInt("src_b", shape.b);
    }
    code_ = GenerateCode(shape, inner_size, outer_size, cfg, has_batch);
  }

  int3 GetGridSize() const override {
    return int3(outer_size_ * cfg_.num_slice_groups,
                cfg_.slices_per_wg * cfg_.num_token_tiles, 1);
  }

  std::vector<int3> GetPossibleKernelWorkGroups(
      TuningType, const GpuInfo&,
      const KernelInfo& kernel_info) const override {
    return FixedWorkGroupIfSupported(work_group_size_, kernel_info);
  }

 private:
  static std::string GenerateCode(const BHWC& shape, int inner_size,
                                  int outer_size, const FusedKernelConfig& cfg,
                                  bool has_batch) {
    const int block_slices = inner_size / 4;
    const int t_tile = cfg.tokens_per_wg;
    const int smem_size = cfg.slices_per_wg * t_tile * outer_size;

    std::string c = "MAIN_FUNCTION($0) {\n";
    absl::StrAppend(&c, "  __local float4 smem[", smem_size, "];\n");
    c += "  int tid_r = ucl::GetLocalId<0>();\n";
    if (cfg.slices_per_wg > 1) {
      c += "  int tid_s = ucl::GetLocalId<1>();\n";
      absl::StrAppend(&c, "  int s_out = ucl::GetGroupId<0>() * ",
                      cfg.slices_per_wg, " + tid_s;\n");
    } else {
      c += "  int s_out = ucl::GetGroupId<0>();\n";
    }
    absl::StrAppend(&c, "  int safe_s_out = min(s_out, ", block_slices - 1,
                    ");\n");
    absl::StrAppend(&c, "  int tok_base = ucl::GetGroupId<1>() * ", t_tile,
                    ";\n");
    for (int k = 0; k < t_tile; ++k) {
      absl::StrAppend(&c, "  int tok", k, " = min(tok_base + ", k,
                      ", args.total_tokens - 1);\n");
      AppendTokenCoords(&c, k, absl::StrCat("tok", k), shape, has_batch);
    }

    // Stage 1: inner block rotation T = X @ R_d^T.
    for (int k = 0; k < t_tile; ++k) {
      absl::StrAppend(&c, "  float4 acc", k, " = ucl::Init<float4>(0.0f);\n");
    }
    absl::StrAppend(&c, "  int src_slice_base = tid_r * ", block_slices, ";\n");
    absl::StrAppend(&c, "  for (int i = 0; i < ", block_slices, "; ++i) {\n");
    c += "    int in_c = 4 * i;\n";
    for (int lane = 0; lane < 4; ++lane) {
      absl::StrAppend(&c, "    float4 w", lane,
                      " = ucl::Convert<float4>(args.inner_weights.Read(in_c + ",
                      lane, ", safe_s_out, 0));\n");
    }
    c += "    int s_in = src_slice_base + i;\n";
    for (int k = 0; k < t_tile; ++k) {
      absl::StrAppend(&c, "    {\n");
      absl::StrAppend(&c,
                      "      float4 v = ucl::Convert<float4>("
                      "args.src_tensor.Read(",
                      TokenCoordArgs(k, shape), ", s_in",
                      TokenBatchSuffix(k, has_batch), "));\n");
      absl::StrAppend(&c, "      acc", k, " += ucl::Init<float4>(v.x) * w0;\n");
      absl::StrAppend(&c, "      acc", k, " += ucl::Init<float4>(v.y) * w1;\n");
      absl::StrAppend(&c, "      acc", k, " += ucl::Init<float4>(v.z) * w2;\n");
      absl::StrAppend(&c, "      acc", k, " += ucl::Init<float4>(v.w) * w3;\n");
      absl::StrAppend(&c, "    }\n");
    }
    c += "  }\n";

    // Store Stage 1 outputs to shared memory and synchronize all threads.
    if (cfg.slices_per_wg > 1) {
      absl::StrAppend(&c, "  int smem_slice_base = tid_s * ",
                      t_tile * outer_size, ";\n");
    }
    const std::string smem_prefix =
        cfg.slices_per_wg > 1 ? "smem_slice_base + " : "";
    for (int k = 0; k < t_tile; ++k) {
      absl::StrAppend(&c, "  smem[", smem_prefix, k * outer_size,
                      " + tid_r] = acc", k, ";\n");
    }
    c += "  ucl::SyncThreads<WorkGroup, Local>();\n";

    // Stage 2: outer block rotation Y = R_m @ T from shared memory.
    for (int k = 0; k < t_tile; ++k) {
      absl::StrAppend(&c, "  float4 out", k, " = ucl::Init<float4>(0.0f);\n");
    }
    absl::StrAppend(&c, "  for (int j = 0; j < ", outer_size / 4, "; ++j) {\n");
    c += "    float4 rw = "
         "ucl::Convert<float4>(args.outer_weights.Read(tid_r, 0, j));\n";
    c += "    int r0 = 4 * j;\n";
    for (int k = 0; k < t_tile; ++k) {
      absl::StrAppend(&c, "    {\n");
      absl::StrAppend(&c, "      int sb = ", smem_prefix, k * outer_size,
                      " + r0;\n");
      absl::StrAppend(&c, "      out", k,
                      " += ucl::Init<float4>(rw.x) * smem[sb + 0];\n");
      absl::StrAppend(&c, "      out", k,
                      " += ucl::Init<float4>(rw.y) * smem[sb + 1];\n");
      absl::StrAppend(&c, "      out", k,
                      " += ucl::Init<float4>(rw.z) * smem[sb + 2];\n");
      absl::StrAppend(&c, "      out", k,
                      " += ucl::Init<float4>(rw.w) * smem[sb + 3];\n");
      absl::StrAppend(&c, "    }\n");
    }
    c += "  }\n";

    // Write rotated outputs in original `[..., C]` layout.
    absl::StrAppend(&c, "  if (s_out < ", block_slices, ") {\n");
    c += "    int dst_s = src_slice_base + s_out;\n";
    for (int k = 0; k < t_tile; ++k) {
      absl::StrAppend(&c, "    if (tok_base + ", k,
                      " < args.total_tokens) {\n");
      // `Write` takes a plain identifier: a linked elementwise operation
      // derives the name of its output variable from this argument.
      absl::StrAppend(&c,
                      "      args.dst_tensor::type res = "
                      "ucl::Convert<args.dst_tensor::type>(out",
                      k, ");\n");
      absl::StrAppend(&c, "      args.dst_tensor.Write(res, ",
                      TokenCoordArgs(k, shape), ", dst_s",
                      TokenBatchSuffix(k, has_batch), ");\n");
      c += "    }\n";
    }
    c += "  }\n";
    c += "}\n";
    return c;
  }

  int outer_size_;
  FusedKernelConfig cfg_;
};

// Token-tiled single-stage inner rotation: Y = X @ rot_inner^T.
// Used for 1-stage (R1-only) rotations and as Stage 1 of the 2-dispatch
// fallback when `outer_size` exceeds device workgroup / shared-memory limits.
class KroneckerRotationInnerOp : public GPUOperation {
 public:
  KroneckerRotationInnerOp(const BHWC& shape, int inner_size, int outer_size,
                           int tokens_per_thread, int num_token_tiles,
                           const int3& work_group_size, bool has_batch)
      : total_slices_(outer_size * (inner_size / 4)),
        num_token_tiles_(num_token_tiles) {
    tensor_to_grid_ = ::ml_drift::TensorToGrid::kCustom;
    work_group_size_ = work_group_size;

    const int total_tokens = shape.b * shape.h * shape.w;
    args_.AddInt("total_tokens", total_tokens);
    if (!(shape.b == 1 && shape.h == 1)) {
      args_.AddInt("src_w", shape.w);
    }
    if (shape.b > 1) {
      args_.AddInt("src_b", shape.b);
    }
    code_ = GenerateCode(shape, inner_size, outer_size, tokens_per_thread,
                         has_batch);
  }

  int3 GetGridSize() const override {
    return int3(total_slices_, num_token_tiles_, 1);
  }

  std::vector<int3> GetPossibleKernelWorkGroups(
      TuningType, const GpuInfo&,
      const KernelInfo& kernel_info) const override {
    // The kernel only uses global ids with bounds checks, so its work group
    // shrinks along X to fit the limit of the compiled kernel.
    int3 work_group_size = work_group_size_;
    if (kernel_info.max_work_group_size > 0) {
      const int max_x = kernel_info.max_work_group_size /
                        (work_group_size.y * work_group_size.z);
      if (max_x < 1) {
        return {};
      }
      work_group_size.x = std::min(work_group_size.x, max_x);
    }
    return {work_group_size};
  }

 private:
  static std::string GenerateCode(const BHWC& shape, int inner_size,
                                  int outer_size, int t_tile, bool has_batch) {
    const int block_slices = inner_size / 4;
    const int total_slices = outer_size * block_slices;
    std::string c = "MAIN_FUNCTION($0) {\n";
    c += "  int S = ucl::GetGlobalId<0>();\n";
    c += "  int t_tile = ucl::GetGlobalId<1>();\n";
    absl::StrAppend(&c, "  int tok_base = t_tile * ", t_tile, ";\n");
    absl::StrAppend(&c, "  if (S >= ", total_slices,
                    " || tok_base >= args.total_tokens) return;\n");
    for (int k = 0; k < t_tile; ++k) {
      absl::StrAppend(&c, "  int tok", k, " = min(tok_base + ", k,
                      ", args.total_tokens - 1);\n");
      AppendTokenCoords(&c, k, absl::StrCat("tok", k), shape, has_batch);
    }
    absl::StrAppend(&c, "  int block_start = (S / ", block_slices, ") * ",
                    block_slices, ";\n");
    c += "  int out_slice = S - block_start;\n";
    for (int k = 0; k < t_tile; ++k) {
      absl::StrAppend(&c, "  float4 acc", k, " = ucl::Init<float4>(0.0f);\n");
    }
    absl::StrAppend(&c, "  for (int i = 0; i < ", block_slices, "; ++i) {\n");
    c += "    int in_c = 4 * i;\n";
    for (int lane = 0; lane < 4; ++lane) {
      absl::StrAppend(&c, "    float4 w", lane,
                      " = ucl::Convert<float4>(args.weights.Read(in_c + ", lane,
                      ", out_slice, 0));\n");
    }
    c += "    int s_in = block_start + i;\n";
    for (int k = 0; k < t_tile; ++k) {
      absl::StrAppend(&c, "    {\n");
      absl::StrAppend(&c,
                      "      float4 v = ucl::Convert<float4>("
                      "args.src_tensor.Read(",
                      TokenCoordArgs(k, shape), ", s_in",
                      TokenBatchSuffix(k, has_batch), "));\n");
      absl::StrAppend(&c, "      acc", k, " += ucl::Init<float4>(v.x) * w0;\n");
      absl::StrAppend(&c, "      acc", k, " += ucl::Init<float4>(v.y) * w1;\n");
      absl::StrAppend(&c, "      acc", k, " += ucl::Init<float4>(v.z) * w2;\n");
      absl::StrAppend(&c, "      acc", k, " += ucl::Init<float4>(v.w) * w3;\n");
      absl::StrAppend(&c, "    }\n");
    }
    c += "  }\n";
    for (int k = 0; k < t_tile; ++k) {
      absl::StrAppend(&c, "  if (tok_base + ", k, " < args.total_tokens) {\n");
      // `Write` takes a plain identifier: a linked elementwise operation
      // derives the name of its output variable from this argument.
      absl::StrAppend(&c,
                      "    args.dst_tensor::type res = "
                      "ucl::Convert<args.dst_tensor::type>(acc",
                      k, ");\n");
      absl::StrAppend(&c, "    args.dst_tensor.Write(res, ",
                      TokenCoordArgs(k, shape), ", S",
                      TokenBatchSuffix(k, has_batch), ");\n");
      c += "  }\n";
    }
    c += "}\n";
    return c;
  }

  int total_slices_;
  int num_token_tiles_;
};

// Fallback outer stage used only when `outer_size` exceeds fused workgroup or
// shared-memory limits.
std::string GenerateOuterFallbackCode(int inner_size, int outer_size,
                                      bool has_batch) {
  const int block_slices = inner_size / 4;
  const std::string batch = has_batch ? ", B" : "";
  std::string c = "MAIN_FUNCTION($0) {\n";
  c += "  int linear_wb = ucl::GetGlobalId<0>();\n";
  c += "  int Y = ucl::GetGlobalId<1>();\n";
  c += "  int S = ucl::GetGlobalId<2>();\n";
  if (has_batch) {
    c += "  int X = linear_wb / args.dst_tensor.Batch();\n";
    c += "  int B = linear_wb % args.dst_tensor.Batch();\n";
  } else {
    c += "  int X = linear_wb;\n";
  }
  c += "  if (X >= args.dst_tensor.Width() || Y >= args.dst_tensor.Height() || "
       "S >= args.dst_tensor.Slices()) return;\n";
  c += "  float4 acc = ucl::Init<float4>(0.0f);\n";
  absl::StrAppend(&c, "  int out_block = S / ", block_slices, ";\n");
  absl::StrAppend(&c, "  int in_slice = S - out_block * ", block_slices, ";\n");
  absl::StrAppend(&c, "  for (int j = 0; j < ", outer_size / 4, "; ++j) {\n");
  c += "    float4 w = "
       "ucl::Convert<float4>(args.weights.Read(out_block, 0, j));\n";
  absl::StrAppend(&c, "    int s0 = j * ", 4 * block_slices, " + in_slice;\n");
  static constexpr const char* kLanes[] = {"x", "y", "z", "w"};
  for (int lane = 0; lane < 4; ++lane) {
    absl::StrAppend(&c, "    acc += ucl::Init<float4>(w.", kLanes[lane],
                    ") * ucl::Convert<float4>(args.src_tensor.Read(X, Y, s0 + ",
                    lane * block_slices, batch, "));\n");
  }
  c += "  }\n";
  // `Write` takes a plain identifier: a linked elementwise operation derives
  // the name of its output variable from this argument.
  c += "  args.dst_tensor::type res = "
       "ucl::Convert<args.dst_tensor::type>(acc);\n";
  absl::StrAppend(&c, "  args.dst_tensor.Write(res, X, Y, S", batch, ");\n");
  c += "}\n";
  return c;
}

// Chooses the work group size of `KroneckerRotationInnerOp` for a grid of
// `total_slices` x `num_token_tiles`. The kernel only uses global ids with
// bounds checks, so the work group grows along Y when the device cannot launch
// `num_token_tiles` work groups in that dimension.
absl::StatusOr<int3> ChooseInnerWorkGroupSize(int total_slices,
                                              int num_token_tiles,
                                              const GpuInfo& gpu_info) {
  const int wg_x =
      std::min(32, SafeLimit(gpu_info.GetMaxWorkGroupSizeForX(), 32));
  const int max_wg_y =
      std::min(SafeLimit(gpu_info.GetMaxWorkGroupSizeForY(), 1),
               SafeLimit(gpu_info.GetMaxWorkGroupTotalSize(), wg_x) / wg_x);
  const uint32_t max_groups_x =
      SafeGroupLimit(gpu_info.GetMaxWorkGroupsCountForX(), 65535u);
  const uint32_t max_groups_y =
      SafeGroupLimit(gpu_info.GetMaxWorkGroupsCountForY(), 65535u);

  int wg_y = 1;
  while (static_cast<uint32_t>((num_token_tiles + wg_y - 1) / wg_y) >
             max_groups_y &&
         wg_y * 2 <= max_wg_y) {
    wg_y *= 2;
  }
  const int groups_x = (total_slices + wg_x - 1) / wg_x;
  const int groups_y = (num_token_tiles + wg_y - 1) / wg_y;
  if (static_cast<uint32_t>(groups_x) > max_groups_x ||
      static_cast<uint32_t>(groups_y) > max_groups_y) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Kronecker rotation needs ", groups_x, " x ", groups_y,
        " work groups, but the device supports at most ", max_groups_x, " x ",
        max_groups_y, "."));
  }
  return int3(wg_x, wg_y, 1);
}

absl::Status ValidateAttributes(const BHWC& shape,
                                const KroneckerRotationAttributes& attr) {
  const bool has_outer = !attr.outer_weights.empty();
  if (!IsKroneckerRotationSupported(shape, attr.inner_size, attr.outer_size,
                                    has_outer)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Kronecker rotation does not support inner_size=", attr.inner_size,
        " and outer_size=", attr.outer_size, " on a tensor of shape [", shape.b,
        ", ", shape.h, ", ", shape.w, ", ", shape.c, "]."));
  }
  const size_t inner_n = static_cast<size_t>(attr.inner_size);
  if (attr.inner_weights.size() != inner_n * inner_n) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Kronecker rotation inner stage expects ", inner_n * inner_n,
        " weights, but got ", attr.inner_weights.size(), "."));
  }
  if (has_outer) {
    const size_t outer_n = static_cast<size_t>(attr.outer_size);
    if (attr.outer_weights.size() != outer_n * outer_n) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Kronecker rotation outer stage expects ", outer_n * outer_n,
          " weights, but got ", attr.outer_weights.size(), "."));
    }
  }
  return absl::OkStatus();
}

absl::Status BuildKroneckerRotationGpuGraph(::ml_drift::ValueId input_id,
                                            ::ml_drift::ValueId output_id,
                                            const std::any& attributes,
                                            GpuModelBuilder* model_builder) {
  if (model_builder == nullptr) {
    return absl::InvalidArgumentError("Null GpuModelBuilder.");
  }
  const auto* attr = std::any_cast<KroneckerRotationAttributes>(&attributes);
  if (attr == nullptr) {
    return absl::InvalidArgumentError("Invalid KroneckerRotationAttributes.");
  }
  ABSL_ASSIGN_OR_RETURN(auto src, model_builder->GetTensor(input_id));
  ABSL_ASSIGN_OR_RETURN(auto dst,
                        AddKroneckerRotation(model_builder, src, *attr));
  return model_builder->UpdateOutputTensor(dst, output_id);
}

}  // namespace

bool IsKroneckerRotationSupported(const BHWC& shape, int inner_size,
                                  int outer_size, bool has_outer_stage) {
  if (inner_size <= 0 || outer_size <= 0 || inner_size % 4 != 0) {
    return false;
  }
  if (has_outer_stage && outer_size % 4 != 0) {
    return false;
  }
  // The kernels index tokens (`B * H * W`) with `int`.
  if (shape.b <= 0 || shape.h <= 0 || shape.w <= 0) {
    return false;
  }
  const int64_t max_tokens = std::numeric_limits<int>::max();
  const int64_t batch_rows = static_cast<int64_t>(shape.b) * shape.h;
  if (batch_rows > max_tokens || batch_rows * shape.w > max_tokens) {
    return false;
  }
  return static_cast<int64_t>(shape.c) ==
         static_cast<int64_t>(inner_size) * outer_size;
}

bool ShouldUseKroneckerRotationKernels(const BHWC& shape, int inner_size,
                                       int outer_size, bool has_outer_stage) {
  return IsKroneckerRotationSupported(shape, inner_size, outer_size,
                                      has_outer_stage);
}

absl::StatusOr<GpuModelBuilder::TensorHandle> AddKroneckerRotation(
    GpuModelBuilder* model_builder, const GpuModelBuilder::TensorHandle& src,
    const KroneckerRotationAttributes& attr) {
  if (model_builder == nullptr) {
    return absl::InvalidArgumentError("Null GpuModelBuilder.");
  }
  const BHWC shape = src.tensor_desc.GetBHWCShape();
  ABSL_RETURN_IF_ERROR(ValidateAttributes(shape, attr));
  // The rotation weights are uploaded with the data type of `src`, which is
  // only converted correctly for these two types.
  const ::ml_drift::DataType data_type = src.tensor_desc.GetDataType();
  if (data_type != ::ml_drift::DataType::kFloat32 &&
      data_type != ::ml_drift::DataType::kFloat16) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Kronecker rotation requires a float32 or float16 tensor, but got ",
        ::ml_drift::ToString(data_type), "."));
  }

  const bool has_outer = !attr.outer_weights.empty();
  const bool has_batch = src.tensor_desc.HasAxis(Axis::kBatch);
  const GpuInfo& gpu_info = model_builder->gpu_info();

  TensorDescriptor dst_desc;
  src.tensor_desc.CopyWithoutData(&dst_desc);
  const GpuModelBuilder::TensorHandle dst = model_builder->AddTensor(dst_desc);

  if (has_outer &&
      src.tensor_desc.GetDataType() == ::ml_drift::DataType::kFloat16) {
    const AppleNaxPrefillConfig nax_cfg = ChooseAppleNaxPrefillConfig(
        src.tensor_desc, shape, attr.inner_size, attr.outer_size, gpu_info);
    if (nax_cfg.supported) {
      const GpuModelBuilder::TensorHandle inner_dst =
          model_builder->AddTensor(dst_desc);
      auto inner_op = std::make_unique<KroneckerRotationAppleNaxInnerPrefillOp>(
          attr.inner_size, attr.outer_size, nax_cfg, has_batch);
      inner_op->AddSrcTensor("src_tensor", src.tensor_desc);
      inner_op->AddDstTensor("dst_tensor", inner_dst.tensor_desc);
      inner_op->args_.AddObject(
          "weights",
          MakeAppleNaxInnerWeightsBuffer(attr.inner_size, attr.inner_weights));
      inner_op->flops_ = static_cast<uint64_t>(shape.DimensionsProduct()) * 2 *
                         attr.inner_size;
      model_builder->AddGpuOperation(
          {src}, {inner_dst}, std::move(inner_op),
          "kronecker_rotation_inner_apple_nax_prefill");

      auto outer_op = std::make_unique<KroneckerRotationAppleNaxOuterPrefillOp>(
          attr.inner_size, attr.outer_size, nax_cfg, has_batch);
      outer_op->AddSrcTensor("src_tensor", inner_dst.tensor_desc);
      outer_op->AddDstTensor("dst_tensor", dst_desc);
      outer_op->args_.AddObject(
          "weights",
          MakeAppleNaxOuterWeightsBuffer(attr.outer_size, attr.outer_weights));
      outer_op->flops_ = static_cast<uint64_t>(shape.DimensionsProduct()) * 2 *
                         attr.outer_size;
      model_builder->AddGpuOperation(
          {inner_dst}, {dst}, std::move(outer_op),
          "kronecker_rotation_outer_apple_nax_prefill");
      return dst;
    }

    const AppleMmaPrefillConfig prefill_cfg = ChooseAppleMmaPrefillConfig(
        src.tensor_desc, shape, attr.inner_size, attr.outer_size, gpu_info);
    if (prefill_cfg.supported) {
      const GpuModelBuilder::TensorHandle inner_weights =
          model_builder->AddConstantTensor(
              MakeAppleMmaInnerWeights(attr.inner_size, attr.inner_weights),
              src.tensor_desc.GetDataType());
      const GpuModelBuilder::TensorHandle outer_weights =
          model_builder->AddConstantTensor(
              MakeAppleMmaOuterWeights(attr.outer_size, attr.outer_weights),
              src.tensor_desc.GetDataType());
      const GpuModelBuilder::TensorHandle inner_dst =
          model_builder->AddTensor(dst_desc);
      auto inner_op = std::make_unique<KroneckerRotationAppleMmaInnerPrefillOp>(
          attr.inner_size, attr.outer_size, prefill_cfg, has_batch);
      inner_op->AddSrcTensor("src_tensor", src.tensor_desc);
      inner_op->AddSrcTensor("inner_weights", inner_weights.tensor_desc);
      inner_op->AddDstTensor("dst_tensor", inner_dst.tensor_desc);
      inner_op->flops_ = static_cast<uint64_t>(shape.DimensionsProduct()) * 2 *
                         attr.inner_size;
      model_builder->AddGpuOperation(
          {src, inner_weights}, {inner_dst}, std::move(inner_op),
          "kronecker_rotation_inner_apple_mma_prefill");

      auto outer_op = std::make_unique<KroneckerRotationAppleMmaOuterPrefillOp>(
          attr.inner_size, attr.outer_size, prefill_cfg, has_batch);
      outer_op->AddSrcTensor("src_tensor", inner_dst.tensor_desc);
      outer_op->AddSrcTensor("outer_weights", outer_weights.tensor_desc);
      outer_op->AddDstTensor("dst_tensor", dst_desc);
      outer_op->flops_ = static_cast<uint64_t>(shape.DimensionsProduct()) * 2 *
                         attr.outer_size;
      model_builder->AddGpuOperation(
          {inner_dst, outer_weights}, {dst}, std::move(outer_op),
          "kronecker_rotation_outer_apple_mma_prefill");
      return dst;
    }

    const AppleMmaKernelConfig mma_cfg =
        ChooseAppleMmaConfig(shape, attr.inner_size, attr.outer_size, gpu_info);
    if (mma_cfg.supported) {
      const GpuModelBuilder::TensorHandle inner_weights =
          model_builder->AddConstantTensor(
              MakeAppleMmaInnerWeights(attr.inner_size, attr.inner_weights),
              src.tensor_desc.GetDataType());
      const GpuModelBuilder::TensorHandle outer_weights =
          model_builder->AddConstantTensor(
              MakeAppleMmaOuterWeights(attr.outer_size, attr.outer_weights),
              src.tensor_desc.GetDataType());
      auto op = std::make_unique<KroneckerRotationAppleMmaOp>(
          shape, attr.inner_size, attr.outer_size, mma_cfg, has_batch);
      op->AddSrcTensor("src_tensor", src.tensor_desc);
      op->AddSrcTensor("inner_weights", inner_weights.tensor_desc);
      op->AddSrcTensor("outer_weights", outer_weights.tensor_desc);
      op->AddDstTensor("dst_tensor", dst_desc);
      op->flops_ = static_cast<uint64_t>(shape.DimensionsProduct()) * 2 *
                   (attr.inner_size + attr.outer_size);
      model_builder->AddGpuOperation({src, inner_weights, outer_weights}, {dst},
                                     std::move(op),
                                     "kronecker_rotation_apple_mma");
      return dst;
    }
  }

  const GpuModelBuilder::TensorHandle inner_weights =
      model_builder->AddConstantTensor(
          MakeInnerStageWeights(attr.inner_size, attr.inner_weights),
          src.tensor_desc.GetDataType());

  if (has_outer) {
    const FusedKernelConfig cfg = ChooseFusedKernelConfig(
        shape, attr.inner_size, attr.outer_size, gpu_info);
    if (cfg.supported) {
      const GpuModelBuilder::TensorHandle outer_weights =
          model_builder->AddConstantTensor(
              MakeOuterStageWeights(attr.outer_size, attr.outer_weights),
              src.tensor_desc.GetDataType());
      auto op = std::make_unique<KroneckerRotationFusedOp>(
          shape, attr.inner_size, attr.outer_size, cfg, has_batch);
      op->AddSrcTensor("src_tensor", src.tensor_desc);
      op->AddSrcTensor("inner_weights", inner_weights.tensor_desc);
      op->AddSrcTensor("outer_weights", outer_weights.tensor_desc);
      op->AddDstTensor("dst_tensor", dst_desc);
      op->flops_ = static_cast<uint64_t>(shape.DimensionsProduct()) * 2 *
                   (attr.inner_size + attr.outer_size);
      model_builder->AddGpuOperation({src, inner_weights, outer_weights}, {dst},
                                     std::move(op), "kronecker_rotation_fused");
      return dst;
    }
  }

  // Single-stage inner rotation (or Stage 1 of the 2-dispatch fallback when
  // `outer_size` exceeds device workgroup / shared-memory limits).
  const int total_tokens = shape.b * shape.h * shape.w;
  const int tokens_per_thread =
      ChooseTokensPerTile(total_tokens, kMaxTokensPerWg);
  const int num_token_tiles = total_tokens / tokens_per_thread +
                              (total_tokens % tokens_per_thread != 0 ? 1 : 0);
  ABSL_ASSIGN_OR_RETURN(
      const int3 inner_work_group_size,
      ChooseInnerWorkGroupSize(attr.outer_size * (attr.inner_size / 4),
                               num_token_tiles, gpu_info));
  const GpuModelBuilder::TensorHandle inner_dst =
      has_outer ? model_builder->AddTensor(dst_desc) : dst;
  auto inner_op = std::make_unique<KroneckerRotationInnerOp>(
      shape, attr.inner_size, attr.outer_size, tokens_per_thread,
      num_token_tiles, inner_work_group_size, has_batch);
  inner_op->AddSrcTensor("src_tensor", src.tensor_desc);
  inner_op->AddSrcTensor("weights", inner_weights.tensor_desc);
  inner_op->AddDstTensor("dst_tensor", dst_desc);
  inner_op->flops_ =
      static_cast<uint64_t>(shape.DimensionsProduct()) * 2 * attr.inner_size;
  model_builder->AddGpuOperation({src, inner_weights}, {inner_dst},
                                 std::move(inner_op),
                                 "kronecker_rotation_inner");
  if (!has_outer) {
    return dst;
  }

  // Stage 2 fallback when `outer_size` does not fit the fused kernel.
  const GpuModelBuilder::TensorHandle outer_weights =
      model_builder->AddConstantTensor(
          MakeOuterStageWeights(attr.outer_size, attr.outer_weights),
          src.tensor_desc.GetDataType());
  auto outer_op = std::make_unique<GPUOperation>();
  outer_op->tensor_to_grid_ = ::ml_drift::TensorToGrid::kWBToX_HDToY_SToZ;
  outer_op->AddSrcTensor("src_tensor", inner_dst.tensor_desc);
  outer_op->AddSrcTensor("weights", outer_weights.tensor_desc);
  outer_op->AddDstTensor("dst_tensor", dst_desc);
  outer_op->code_ =
      GenerateOuterFallbackCode(attr.inner_size, attr.outer_size, has_batch);
  outer_op->flops_ =
      static_cast<uint64_t>(shape.DimensionsProduct()) * 2 * attr.outer_size;
  model_builder->AddGpuOperation({inner_dst, outer_weights}, {dst},
                                 std::move(outer_op),
                                 "kronecker_rotation_outer");
  return dst;
}

absl::Status CreateKroneckerRotationFromNode(
    const std::vector<::ml_drift::Value*>& inputs,
    const std::vector<::ml_drift::Value*>& outputs,
    const ::ml_drift::Node& node, GpuModelBuilder* model_builder) {
  if (inputs.size() != 1 || outputs.size() != 1) {
    return absl::InvalidArgumentError(
        "Kronecker rotation expects 1 input and 1 output.");
  }
  return BuildKroneckerRotationGpuGraph(
      inputs[0]->id, outputs[0]->id, node.operation.attributes, model_builder);
}

absl::Status CreateKroneckerRotationFromIrOp(
    const std::vector<const ::ml_drift::ir::IrTensor*>& inputs,
    const std::vector<const ::ml_drift::ir::IrTensor*>& outputs,
    const ::ml_drift::ir::IrOp& op, GpuModelBuilder* model_builder) {
  if (inputs.size() != 1 || outputs.size() != 1) {
    return absl::InvalidArgumentError(
        "Kronecker rotation expects 1 input and 1 output.");
  }
  return BuildKroneckerRotationGpuGraph(inputs[0]->id, outputs[0]->id, op.attr,
                                        model_builder);
}

}  // namespace litert::ml_drift
