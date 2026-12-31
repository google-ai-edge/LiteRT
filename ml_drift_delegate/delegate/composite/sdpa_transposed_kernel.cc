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

#include "ml_drift_delegate/delegate/composite/sdpa_transposed_kernel.h"

#include <algorithm>
#include <any>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_replace.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/kernel_info.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/tuning_type.h"  // from @ml_drift
#include "ml_drift/common/task/weights_layout.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/sdpa_transposed_parser.h"
#include "ml_drift_delegate/delegate/composite/sdpa_transposed_support.h"

namespace litert::ml_drift {

namespace {

// Resolves `#pragma OPENCL EXTENSION ucl_wave_simd: enable` and the wave-SIMD
// intrinsics (`ucl::WaveSum`, `ucl::WaveMax`, `ucl::WaveShuffleXor`) to the
// target shading language, following `ResolveWaveMemory` in
// `wave_memory_util.cc`.
void ResolveWaveSimd(const ::ml_drift::GpuInfo& gpu_info, std::string* code) {
  const std::string kExtDecl = "#pragma OPENCL EXTENSION ucl_wave_simd: enable";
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
  absl::string_view wave_shuffle_xor = "sub_group_shuffle_xor";
  if (gpu_info.IsApiMetal()) {
    wave_sum = "simd_sum";
    wave_max = "simd_max";
    wave_shuffle_xor = "simd_shuffle_xor";
  } else if (gpu_info.IsGlsl() || gpu_info.IsApiWebGpu()) {
    wave_sum = "subgroupAdd";
    wave_max = "subgroupMax";
    wave_shuffle_xor = "subgroupShuffleXor";
  }
  absl::StrReplaceAll({{"ucl::WaveSum", wave_sum},
                       {"ucl::WaveMax", wave_max},
                       {"ucl::WaveShuffleXor", wave_shuffle_xor}},
                      code);
}

// Whether a mask, if present, is unbatched and shared by all heads with one row
// (broadcast) or one row per query token, covering every cache entry.
bool IsSupportedFlashMask(const ::ml_drift::BHWC& q_shape,
                          const ::ml_drift::BHWC& k_shape,
                          const ::ml_drift::TensorDescriptor* mask_desc) {
  if (mask_desc == nullptr) {
    // Mask is optional (e.g. unmasked or causal-only attention with a pruned
    // mask), so a null mask is supported by the fused flash kernels.
    return true;
  }
  const ::ml_drift::BHWC mask_shape = mask_desc->GetBHWCShape();
  return mask_shape.b == 1 && !mask_desc->HasAxis(::ml_drift::Axis::kBatch) &&
         mask_shape.h == 1 &&
         (mask_shape.w == 1 || mask_shape.w == q_shape.w) &&
         mask_shape.c >= k_shape.w;
}

// Whether the fused Flash-Decode kernel supports these shapes. K and V must be
// float BUFFER tensors in the packed layout written by `odml.cache_update`, the
// shapes must pass `IsSupportedFlashSdpaShape`, and a mask must be shared by
// all heads with one row, or one row per query token, that covers every cache
// entry.
bool IsSupportedFlashDecode(const ::ml_drift::GpuInfo& gpu_info,
                            const ::ml_drift::BHWC& q_shape,
                            const ::ml_drift::TensorDescriptor& k_desc,
                            const ::ml_drift::TensorDescriptor& v_desc,
                            const ::ml_drift::TensorDescriptor* mask_desc) {
  if (k_desc.GetStorageType() != ::ml_drift::TensorStorageType::kBuffer ||
      v_desc.GetStorageType() != ::ml_drift::TensorStorageType::kBuffer) {
    return false;
  }
  if (!::ml_drift::IsFloatType(k_desc.GetDataType()) ||
      !::ml_drift::IsFloatType(v_desc.GetDataType())) {
    return false;
  }
  const ::ml_drift::BHWC k_shape = k_desc.GetBHWCShape();
  if (!IsSupportedFlashMask(q_shape, k_shape, mask_desc)) {
    return false;
  }
  return IsSupportedFlashSdpaShape(gpu_info, q_shape, k_shape);
}

// TODO(b/552147487): Benchmark the kernel on Nvidia GPUs.
class FusedFlashDecodeSdpaOp : public ::ml_drift::GPUOperation {
 public:
  FusedFlashDecodeSdpaOp(const ::ml_drift::int3& work_group_size,
                         int head_groups, int splits = 1)
      : head_groups_(head_groups), splits_(splits) {
    work_group_size_ = work_group_size;
  }

  ::ml_drift::int3 GetGridSize() const override {
    if (work_group_size_.z > 1) {
      return ::ml_drift::int3(src_[0]->Width() * splits_,
                              head_groups_ * work_group_size_.y,
                              work_group_size_.z);
    }
    return ::ml_drift::int3(work_group_size_.x, head_groups_,
                            src_[0]->Width() * splits_);
  }

  std::vector<::ml_drift::int3> GetPossibleKernelWorkGroups(
      ::ml_drift::TuningType tuning_type, const ::ml_drift::GpuInfo& gpu_info,
      const ::ml_drift::KernelInfo& kernel_info) const override {
    // The kernel code is generated for this exact work group size, so it
    // cannot shrink. Report no dispatch, which fails tuning with an error,
    // rather than launch a work group the compiled pipeline would reject.
    if (kernel_info.max_work_group_size > 0 &&
        work_group_size_.x * work_group_size_.y * work_group_size_.z >
            kernel_info.max_work_group_size) {
      return {};
    }
    return {work_group_size_};
  }
  FusedFlashDecodeSdpaOp(FusedFlashDecodeSdpaOp&&) = default;
  FusedFlashDecodeSdpaOp& operator=(FusedFlashDecodeSdpaOp&&) = default;
  FusedFlashDecodeSdpaOp(const FusedFlashDecodeSdpaOp&) = delete;
  FusedFlashDecodeSdpaOp& operator=(const FusedFlashDecodeSdpaOp&) = delete;

 private:
  int head_groups_ = 1;
  int splits_ = 1;
};

// Combines the per-split partial results of `FusedFlashDecodeSdpaOp` when
// `splits > 1`. One work item handles one channel slice of one query head and
// token.
class FusedFlashDecodeCombineOp : public ::ml_drift::GPUOperation {
 public:
  FusedFlashDecodeCombineOp(int slices, int q_heads, int splits)
      : slices_(slices), q_heads_(q_heads), splits_(splits) {}

  ::ml_drift::int3 GetGridSize() const override {
    return ::ml_drift::int3(slices_, q_heads_, src_[0]->Width() / splits_);
  }

  std::vector<::ml_drift::int3> GetPossibleKernelWorkGroups(
      ::ml_drift::TuningType tuning_type, const ::ml_drift::GpuInfo& gpu_info,
      const ::ml_drift::KernelInfo& kernel_info) const override {
    return {work_group_size_};
  }

  FusedFlashDecodeCombineOp(FusedFlashDecodeCombineOp&&) = default;
  FusedFlashDecodeCombineOp& operator=(FusedFlashDecodeCombineOp&&) = default;
  FusedFlashDecodeCombineOp(const FusedFlashDecodeCombineOp&) = delete;
  FusedFlashDecodeCombineOp& operator=(const FusedFlashDecodeCombineOp&) =
      delete;

 private:
  int slices_ = 1;
  int q_heads_ = 1;
  int splits_ = 1;
};

// Generates the shader code that bounds `active_tokens` by the causal position
// of query `X` when the BOOL causal mask was pruned (`attr.is_causal` without a
// mask tensor). Expects `active_tokens` and, with `has_param`,
// `has_active_tokens` (whether `params` held an in-range active token count) to
// be defined.
//
// Multi-token queries clamp to `q_start + X + 1`. `q_start` is read from
// `param[0]` when it is in range (0 < q_start < active_tokens); otherwise the
// queries are assumed to be the last `q.Width()` active tokens. When a
// fixed-width prefill signature processes a partial chunk, the query columns
// at or past the active tokens (`q_start + X >= active_tokens`) are padding:
// they get no keys (`active_tokens = 0`), so the kernel writes zeros for them
// without reading K/V, as the MMA prefill kernel does.
//
// A single-token decode query is the newest token, so the active token count
// is already its causal bound. On a sliding-window ring-buffer cache,
// `param[0]` is the ring write offset (step % window) rather than an absolute
// position, and clamping to it would drop visible keys once the ring wraps. So
// `param[0]` only bounds a single query when the active token count is missing
// or out of range, and only if `param[0]` itself is in range
// (0 < param[0] < cache_size).
//
// The code avoids C-style casts and conditional expressions that are not the
// whole right-hand side of an assignment, which the WebGPU WGSL preprocessor
// can not convert.
std::string GenerateImplicitCausalBoundCode(bool has_param,
                                            bool is_single_query) {
  if (is_single_query) {
    if (!has_param) return "";
    return R"(
  if (!has_active_tokens) {
    float4 p_start_vec = ucl::Convert<float4>(args.params.Read(0, 0, 0, 0));
    int start_val = ucl::Convert<int>(p_start_vec.x);
    if (start_val > 0 && start_val < active_tokens) {
      active_tokens = start_val + 1;
    }
  }
)";
  }
  if (!has_param) {
    // Without `params`, the query tokens are the last `q.Width()` entries.
    return R"(
  {
    int q_start = max(0, active_tokens - args.q.Width());
    if (q_start + X < active_tokens) {
      active_tokens = q_start + X + 1;
    } else {
      active_tokens = 0;
    }
  }
)";
  }
  return R"(
  {
    float4 p_start_vec = ucl::Convert<float4>(args.params.Read(0, 0, 0, 0));
    int start_val = ucl::Convert<int>(p_start_vec.x);
    int q_start = max(0, active_tokens - args.q.Width());
    if (start_val > 0 && start_val < active_tokens) {
      q_start = start_val;
    }
    if (q_start + X < active_tokens) {
      active_tokens = q_start + X + 1;
    } else {
      active_tokens = 0;
    }
  }
)";
}

// Generates the wave-SIMD (32-lane) reduction Flash-Decode kernel source.
//
// Execution model:
// - `num_simd_groups` waves per work group (32 lanes per wave, e.g. 8 or 16
//   waves = 256 or 512 work items). Launch shape: (1, 32, num_simd_groups).
// - Grid: X = sequence index * splits, Y = query head group * 32, Z = waves.
// - Each work group processes `heads` GQA sibling query heads that share one
//   K/V head so every K and V cache read is reused across all `heads` queries,
//   and one `split` of the K/V sequence so models with few K/V heads occupy all
//   GPU compute units.
// - Within each wave, the 32 lanes compute channel-parallel dot products
//   across `slices_per_lane = ceil(slices / 32)` slices per lane (supporting
//   head_dim up to 512) reduced in FP32 via `ucl::WaveSum`.
// - Cross-wave reduction: wave 0 reduces s_m, s_l, and 32-slice tiles of s_acc
//   in local memory using `ucl::WaveMax` and `ucl::WaveSum`. With `splits > 1`,
//   each split writes its unnormalized output and `(m, l)` pair to `part`, and
//   `FusedFlashDecodeCombineOp` merges the splits.
//
// Masked keys and keys past `active_tokens` get the score -1e30 (a boolean
// mask) or the additive mask value; any score below -9000 contributes a
// probability of exactly 0, so waves whose keys are all masked do not add
// `exp2(0) = 1` weights.
//
// The softmax and the accumulators are FP32, while Q, K, V and the output keep
// their storage type, so memory traffic does not change. In FP16, the running
// sums of a long context drop small weights (adding a weight below 1 no longer
// changes an FP16 sum above 2048), and head dims 256 and 512 sum 2-4x as many
// products per logit as head dim 128.
//
// Unrolling: `heads`, `slices_per_lane` and `unroll_chunks` are compile-time
// constants, and the generated code unrolls every loop over them.
// `GetFlashDecodeConfig` keeps them small: `slices_per_lane` (head_dim / 128,
// rounded up) is 1 to 4, `heads * slices_per_lane` is at most 4, and
// `unroll_chunks` is 4 for one head and 2 for grouped heads. A lane thus holds
// at most 4 float4 query and 4 float4 accumulator registers, and the main loop
// unrolls at most 16 four-key dot products and value updates per lane (one
// head with 4 slices per lane), or 8 with grouped heads. Each attention shape
// compiles one kernel variant at model init, plus the combine kernel when
// `splits > 1`.
//
// The kernel is declared with
// `[[max_total_threads_per_threadgroup(32 * num_simd_groups)]]`. Without it,
// the Metal compiler may size the pipeline's register allocation so that
// `maxTotalThreadsPerThreadgroup` falls below the fixed launch size (seen on
// paravirtualized Apple GPUs: 384 for 512 work items with FP32
// accumulators), and the dispatch then silently writes nothing.
std::string GenerateWaveSimdFlashDecodeCode(
    int num_simd_groups, int heads, int splits, int slices, int gqa_ratio,
    int k_stride_head, int k_stride_slice, int v_stride_head, int v_stride_s,
    bool has_mask, bool is_bool_mask, int mask_width, bool has_param,
    bool is_causal, bool is_single_query, bool has_softcap,
    bool is_flattened_dst) {
  const int slices_per_lane = (slices + 31) / 32;
  const bool exact_32 = (slices % 32 == 0);
  const int unroll_chunks = (heads == 1) ? 4 : 2;
  const int v_stride_unroll = v_stride_s * unroll_chunks;
  const std::string mask_row = mask_width == 1 ? "0" : "X";
  auto head_expr = [heads](int h) -> std::string {
    if (heads == 1) return "head_group";
    if (h == 0) return "head0";
    return absl::StrCat("head0 + ", h);
  };

  std::string op_code = R"(
#pragma OPENCL EXTENSION ucl_wave_simd: enable
[[max_total_threads_per_threadgroup($WG_THREADS)]]
MAIN_FUNCTION($0) {
)";
  if (splits > 1) {
    absl::StrAppend(&op_code,
                    "  int X_split = ucl::GetGlobalId<0>();\n"
                    "  int X = X_split / ",
                    splits,
                    ";\n"
                    "  int split = X_split % ",
                    splits, ";\n");
  } else {
    op_code += "  int X = ucl::GetGlobalId<0>();\n";
  }
  op_code += "  int head_group = ucl::GetGroupId<1>();\n";
  if (heads > 1) {
    absl::StrAppend(&op_code, "  int head0 = head_group * ", heads, ";\n");
  }
  absl::StrAppend(&op_code, R"(  int simd_id = ucl::GetLocalId<2>();
  int tid = ucl::GetLocalId<1>();

  __local float s_m[)",
                  heads, R"(][$NSG];
  __local float s_l[)",
                  heads, R"(][$NSG];
  __local float s_w[)",
                  heads, R"(][$NSG];
  __local float4 s_acc[)",
                  heads, R"(][32][$NSG];

  // Every wave writes its own `s_m` / `s_l` slot before the first barrier, so
  // the slots need no initialization. Initializing them from wave 0 without a
  // barrier would race with those writes and could drop the keys of a wave
  // that finishes before wave 0 starts.
  int active_tokens = args.cache_size;
)");

  if (has_param) {
    op_code += R"(
  int param_slice = args.src_end_ch_index / 4;
  int param_comp = args.src_end_ch_index % 4;
  float4 p_vec = ucl::Convert<float4>(args.params.Read(0, 0, param_slice, 0));
  float p_raw = (param_comp == 0) ? p_vec.x : ((param_comp == 1) ? p_vec.y : ((param_comp == 2) ? p_vec.z : p_vec.w));
  int param_val = (int)p_raw;
  bool has_active_tokens = param_val > 0 && param_val <= args.cache_size;
  if (has_active_tokens) {
    active_tokens = param_val;
  }
)";
  }
  if (!has_mask && is_causal) {
    op_code += GenerateImplicitCausalBoundCode(has_param, is_single_query);
  }

  op_code += "\n  int total_chunks = (active_tokens + 3) / 4;\n";
  if (splits > 1) {
    absl::StrAppend(
        &op_code, "  int chunks_per_split = (total_chunks + ", splits - 1,
        ") / ", splits,
        ";\n"
        "  int split_chunk_start = min(total_chunks, split * "
        "chunks_per_split);\n"
        "  int split_chunk_end = min(total_chunks, split_chunk_start + "
        "chunks_per_split);\n"
        "  int split_key_end = min(active_tokens, split_chunk_end * 4);\n"
        "  int split_chunks = split_chunk_end - split_chunk_start;\n"
        "  int chunks_per_simd = (split_chunks + $NSG - 1) / $NSG;\n"
        "  int chunk_start = split_chunk_start + min(split_chunks, simd_id * "
        "chunks_per_simd);\n"
        "  int chunk_end = min(split_chunk_end, chunk_start + "
        "chunks_per_simd);\n");
  } else {
    op_code += R"(  int split_key_end = active_tokens;
  int chunks_per_simd = (total_chunks + $NSG - 1) / $NSG;
  int chunk_start = min(total_chunks, simd_id * chunks_per_simd);
  int chunk_end = min(total_chunks, chunk_start + chunks_per_simd);
)";
  }
  const std::string kv_head_expr =
      (gqa_ratio % heads == 0)
          ? (gqa_ratio > heads
                 ? absl::StrCat("head_group / ", gqa_ratio / heads)
                 : "head_group")
          : absl::StrCat("(", head_expr(0), ") / ", gqa_ratio);
  absl::StrAppend(&op_code,
                  "  int safe_chunk_end = max(chunk_start, min(chunk_end, "
                  "split_key_end / 4));\n\n"
                  "  int kv_head = ",
                  kv_head_expr,
                  ";\n"
                  "  int chunk = chunk_start;\n"
                  "  int k_idx = kv_head * ",
                  k_stride_head, " + tid * ", k_stride_slice,
                  " + chunk * 4;\n"
                  "  int v_idx = kv_head * ",
                  v_stride_head, " + tid * 4 + chunk * ", v_stride_s, ";\n");

  if (!exact_32) {
    const int last_base = (slices_per_lane - 1) * 32;
    absl::StrAppend(
        &op_code, "  int s_last_raw = tid + ", last_base,
        ";\n  int s_last = min(s_last_raw, ", slices - 1,
        ");\n  int k_idx_last = kv_head * ", k_stride_head, " + s_last * ",
        k_stride_slice, " + chunk * 4;\n  int v_idx_last = kv_head * ",
        v_stride_head, " + s_last * 4 + chunk * ", v_stride_s, ";\n");
  }

  for (int h = 0; h < heads; ++h) {
    const std::string h_str = head_expr(h);
    for (int r = 0; r < slices_per_lane; ++r) {
      if (exact_32 || r + 1 < slices_per_lane) {
        const std::string s_expr =
            r == 0 ? "tid" : absl::StrCat("tid + ", r * 32);
        absl::StrAppend(&op_code, "  float4 q_", h, "_", r,
                        " = ucl::Convert<float4>(args.q.Read(X, ", h_str, ", ",
                        s_expr, "));\n");
      } else {
        absl::StrAppend(&op_code, "  float4 q_", h, "_", r,
                        " = (s_last_raw < args.slices) ? "
                        "ucl::Convert<float4>(args.q.Read(X, ",
                        h_str, ", s_last)) : float4(0.0f);\n");
      }
      absl::StrAppend(&op_code, "  float4 out_acc_", h, "_", r,
                      " = float4(0.0f);\n");
    }
    absl::StrAppend(&op_code, "  float m_prev_", h,
                    " = -1.0e30f;\n  float l_prev_", h, " = 0.0f;\n");
  }

  absl::StrAppend(&op_code,
                  "  const float inv_ln2 = 1.4426950408889634f;\n\n"
                  "  for (; chunk + ",
                  unroll_chunks - 1,
                  " < safe_chunk_end; chunk += ", unroll_chunks, ") {\n");

  auto k_addr_expr = [&](int r, int key_offset) -> std::string {
    if (exact_32 || r + 1 < slices_per_lane) {
      return absl::StrCat("k_idx + ", r * 32 * k_stride_slice + key_offset);
    }
    return absl::StrCat("k_idx_last + ", key_offset);
  };
  auto v_addr_expr = [&](int r, int block_idx,
                         int key_in_block) -> std::string {
    if (exact_32 || r + 1 < slices_per_lane) {
      return absl::StrCat("v_idx + ",
                          block_idx * v_stride_s + r * 128 + key_in_block);
    }
    return absl::StrCat("v_idx_last + ", block_idx * v_stride_s + key_in_block);
  };

  for (int m = 0; m < unroll_chunks; ++m) {
    for (int h = 0; h < heads; ++h) {
      absl::StrAppend(&op_code, "    float4 d_", h, "_", m, ";\n");
    }
    op_code += "    {\n";
    for (int r = 0; r < slices_per_lane; ++r) {
      const int k_off = m * 4;
      absl::StrAppend(
          &op_code,
          "      {\n        float4 k0 = ucl::Convert<float4>(args.k.Read(",
          k_addr_expr(r, k_off + 0), "));\n",
          "        float4 k1 = ucl::Convert<float4>(args.k.Read(",
          k_addr_expr(r, k_off + 1), "));\n",
          "        float4 k2 = ucl::Convert<float4>(args.k.Read(",
          k_addr_expr(r, k_off + 2), "));\n",
          "        float4 k3 = ucl::Convert<float4>(args.k.Read(",
          k_addr_expr(r, k_off + 3), "));\n");
      for (int h = 0; h < heads; ++h) {
        if (r == 0) {
          absl::StrAppend(&op_code, "        d_", h, "_", m, " = float4(dot(q_",
                          h, "_0, k0), dot(q_", h, "_0, k1), dot(q_", h,
                          "_0, k2), dot(q_", h, "_0, k3));\n");
        } else {
          absl::StrAppend(&op_code, "        d_", h, "_", m,
                          " += float4(dot(q_", h, "_", r, ", k0), dot(q_", h,
                          "_", r, ", k1), dot(q_", h, "_", r, ", k2), dot(q_",
                          h, "_", r, ", k3));\n");
        }
      }
      op_code += "      }\n";
    }
    for (int h = 0; h < heads; ++h) {
      absl::StrAppend(&op_code, "      d_", h, "_", m, " = ucl::WaveSum(d_", h,
                      "_", m, ");\n");
    }
    op_code += "    }\n";
  }

  if (has_softcap) {
    for (int m = 0; m < unroll_chunks; ++m) {
      for (int h = 0; h < heads; ++h) {
        absl::StrAppend(&op_code, "    d_", h, "_", m,
                        " = args.softcap * tanh(d_", h, "_", m,
                        " / args.softcap);\n");
      }
    }
  }

  if (has_mask) {
    for (int m = 0; m < unroll_chunks; ++m) {
      absl::StrAppend(
          &op_code, "    float4 m_vec", m,
          " = ucl::Convert<float4>(args.mask.Read($MROW, 0, chunk + ", m,
          "));\n");
      for (int h = 0; h < heads; ++h) {
        if (is_bool_mask) {
          absl::StrAppend(&op_code, "    d_", h, "_", m, " = select(d_", h, "_",
                          m, ", float4(-1.0e30f), m_vec", m, " < 0.5f);\n");
        } else {
          absl::StrAppend(&op_code, "    d_", h, "_", m, " += m_vec", m, ";\n");
        }
      }
    }
  }

  for (int h = 0; h < heads; ++h) {
    if (unroll_chunks == 4) {
      absl::StrAppend(&op_code, "    float4 m_c_", h, " = max(max(d_", h,
                      "_0, d_", h, "_1), max(d_", h, "_2, d_", h, "_3));\n");
    } else {
      absl::StrAppend(&op_code, "    float4 m_c_", h, " = max(d_", h, "_0, d_",
                      h, "_1);\n");
    }
    absl::StrAppend(&op_code, "    float m_chunk_", h, " = max(max(m_c_", h,
                    ".x, m_c_", h, ".y), max(m_c_", h, ".z, m_c_", h,
                    ".w));\n    float m_new_", h, " = max(m_prev_", h,
                    ", m_chunk_", h, ");\n    float alpha_", h,
                    " = exp2((m_prev_", h, " - m_new_", h, ") * inv_ln2);\n");
    for (int m = 0; m < unroll_chunks; ++m) {
      absl::StrAppend(&op_code, "    float4 p_", h, "_", m, " = exp2((d_", h,
                      "_", m, " - m_new_", h, ") * inv_ln2);\n");
      if (has_mask) {
        absl::StrAppend(&op_code, "    p_", h, "_", m, " = select(p_", h, "_",
                        m, ", float4(0.0f), d_", h, "_", m,
                        " < float4(-9000.0f));\n");
      }
    }
    if (unroll_chunks == 4) {
      absl::StrAppend(&op_code, "    float4 p_sum_v_", h, " = (p_", h,
                      "_0 + p_", h, "_1) + (p_", h, "_2 + p_", h, "_3);\n");
    } else {
      absl::StrAppend(&op_code, "    float4 p_sum_v_", h, " = p_", h, "_0 + p_",
                      h, "_1;\n");
    }
    absl::StrAppend(&op_code, "    float p_sum_", h, " = (p_sum_v_", h,
                    ".x + p_sum_v_", h, ".y) + (p_sum_v_", h, ".z + p_sum_v_",
                    h, ".w);\n    l_prev_", h, " = fma(l_prev_", h, ", alpha_",
                    h, ", p_sum_", h, ");\n    m_prev_", h, " = m_new_", h,
                    ";\n");
    for (int r = 0; r < slices_per_lane; ++r) {
      absl::StrAppend(&op_code, "    out_acc_", h, "_", r, " *= alpha_", h,
                      ";\n");
    }
  }

  for (int r = 0; r < slices_per_lane; ++r) {
    for (int m = 0; m < unroll_chunks; ++m) {
      absl::StrAppend(
          &op_code,
          "    {\n      float4 v0 = ucl::Convert<float4>(args.v.Read(",
          v_addr_expr(r, m, 0), "));\n",
          "      float4 v1 = ucl::Convert<float4>(args.v.Read(",
          v_addr_expr(r, m, 1), "));\n",
          "      float4 v2 = ucl::Convert<float4>(args.v.Read(",
          v_addr_expr(r, m, 2), "));\n",
          "      float4 v3 = ucl::Convert<float4>(args.v.Read(",
          v_addr_expr(r, m, 3), "));\n");
      for (int h = 0; h < heads; ++h) {
        absl::StrAppend(&op_code, "      out_acc_", h, "_", r, " = fma(p_", h,
                        "_", m, ".x, v0, fma(p_", h, "_", m, ".y, v1, fma(p_",
                        h, "_", m, ".z, v2, fma(p_", h, "_", m,
                        ".w, v3, out_acc_", h, "_", r, "))));\n");
      }
      op_code += "    }\n";
    }
  }

  absl::StrAppend(&op_code, "    k_idx += ", 4 * unroll_chunks,
                  ";\n    v_idx += ", v_stride_unroll, ";\n");
  if (!exact_32) {
    absl::StrAppend(&op_code, "    k_idx_last += ", 4 * unroll_chunks,
                    ";\n    v_idx_last += ", v_stride_unroll, ";\n");
  }
  op_code += R"(  }

  for (; chunk < chunk_end; ++chunk) {
    bool v_k1 = (chunk * 4 + 1) < split_key_end;
    bool v_k2 = (chunk * 4 + 2) < split_key_end;
    bool v_k3 = (chunk * 4 + 3) < split_key_end;
)";
  for (int h = 0; h < heads; ++h) {
    absl::StrAppend(&op_code, "    float4 d_", h, ";\n");
  }
  op_code += "    {\n";
  for (int r = 0; r < slices_per_lane; ++r) {
    absl::StrAppend(
        &op_code,
        "      {\n        float4 k0 = ucl::Convert<float4>(args.k.Read(",
        k_addr_expr(r, 0), "));\n",
        "        float4 k1 = v_k1 ? ucl::Convert<float4>(args.k.Read(",
        k_addr_expr(r, 1), ")) : float4(0.0f);\n",
        "        float4 k2 = v_k2 ? ucl::Convert<float4>(args.k.Read(",
        k_addr_expr(r, 2), ")) : float4(0.0f);\n",
        "        float4 k3 = v_k3 ? ucl::Convert<float4>(args.k.Read(",
        k_addr_expr(r, 3), ")) : float4(0.0f);\n");
    for (int h = 0; h < heads; ++h) {
      if (r == 0) {
        absl::StrAppend(&op_code, "        d_", h, " = float4(dot(q_", h,
                        "_0, k0), dot(q_", h, "_0, k1), dot(q_", h,
                        "_0, k2), dot(q_", h, "_0, k3));\n");
      } else {
        absl::StrAppend(&op_code, "        d_", h, " += float4(dot(q_", h, "_",
                        r, ", k0), dot(q_", h, "_", r, ", k1), dot(q_", h, "_",
                        r, ", k2), dot(q_", h, "_", r, ", k3));\n");
      }
    }
    op_code += "      }\n";
  }
  for (int h = 0; h < heads; ++h) {
    absl::StrAppend(&op_code, "      d_", h, " = ucl::WaveSum(d_", h, ");\n");
  }
  op_code += "    }\n";

  if (has_softcap) {
    for (int h = 0; h < heads; ++h) {
      absl::StrAppend(&op_code, "    d_", h, " = args.softcap * tanh(d_", h,
                      " / args.softcap);\n");
    }
  }

  if (has_mask) {
    op_code +=
        "    float4 m_vec = ucl::Convert<float4>(args.mask.Read($MROW, 0, "
        "chunk));\n";
    for (int h = 0; h < heads; ++h) {
      absl::StrAppend(
          &op_code,
          "    if (args.is_bool_mask) {\n"
          "      if (m_vec.x < 0.5f || (chunk * 4 + 0) >= split_key_end) d_",
          h,
          ".x = -1.0e30f;\n"
          "      if (m_vec.y < 0.5f || !v_k1) d_",
          h,
          ".y = -1.0e30f;\n"
          "      if (m_vec.z < 0.5f || !v_k2) d_",
          h,
          ".z = -1.0e30f;\n"
          "      if (m_vec.w < 0.5f || !v_k3) d_",
          h,
          ".w = -1.0e30f;\n"
          "    } else {\n"
          "      d_",
          h,
          " += m_vec;\n"
          "      if ((chunk * 4 + 0) >= split_key_end) d_",
          h,
          ".x = -1.0e30f;\n"
          "      if (!v_k1) d_",
          h,
          ".y = -1.0e30f;\n"
          "      if (!v_k2) d_",
          h,
          ".z = -1.0e30f;\n"
          "      if (!v_k3) d_",
          h,
          ".w = -1.0e30f;\n"
          "    }\n");
    }
  } else {
    for (int h = 0; h < heads; ++h) {
      absl::StrAppend(&op_code, "    if ((chunk * 4 + 0) >= split_key_end) d_",
                      h,
                      ".x = -1.0e30f;\n"
                      "    if (!v_k1) d_",
                      h,
                      ".y = -1.0e30f;\n"
                      "    if (!v_k2) d_",
                      h,
                      ".z = -1.0e30f;\n"
                      "    if (!v_k3) d_",
                      h, ".w = -1.0e30f;\n");
    }
  }

  for (int h = 0; h < heads; ++h) {
    absl::StrAppend(&op_code, "    float m_new_", h, " = max(m_prev_", h,
                    ", max(max(d_", h, ".x, d_", h, ".y), max(d_", h, ".z, d_",
                    h, ".w)));\n    float alpha_", h, " = exp2((m_prev_", h,
                    " - m_new_", h, ") * inv_ln2);\n    float4 p_", h,
                    " = exp2((d_", h, " - m_new_", h, ") * inv_ln2);\n    p_",
                    h, " = select(p_", h, ", float4(0.0f), d_", h, " < float4(",
                    (has_mask ? "-9000.0f" : "-1.0e20f"), "));\n    l_prev_", h,
                    " = fma(l_prev_", h, ", alpha_", h, ", (p_", h, ".x + p_",
                    h, ".y) + (p_", h, ".z + p_", h, ".w));\n    m_prev_", h,
                    " = m_new_", h, ";\n");
  }

  for (int r = 0; r < slices_per_lane; ++r) {
    absl::StrAppend(
        &op_code, "    {\n      float4 v0 = ucl::Convert<float4>(args.v.Read(",
        v_addr_expr(r, 0, 0), "));\n",
        "      float4 v1 = v_k1 ? ucl::Convert<float4>(args.v.Read(",
        v_addr_expr(r, 0, 1), ")) : float4(0.0f);\n",
        "      float4 v2 = v_k2 ? ucl::Convert<float4>(args.v.Read(",
        v_addr_expr(r, 0, 2), ")) : float4(0.0f);\n",
        "      float4 v3 = v_k3 ? ucl::Convert<float4>(args.v.Read(",
        v_addr_expr(r, 0, 3), ")) : float4(0.0f);\n");
    for (int h = 0; h < heads; ++h) {
      absl::StrAppend(&op_code, "      out_acc_", h, "_", r, " = fma(out_acc_",
                      h, "_", r, ", alpha_", h, ", fma(p_", h, ".x, v0, fma(p_",
                      h, ".y, v1, fma(p_", h, ".z, v2, p_", h,
                      ".w * v3))));\n");
    }
    op_code += "    }\n";
  }

  absl::StrAppend(&op_code, "    k_idx += 4;\n    v_idx += ", v_stride_s,
                  ";\n");
  if (!exact_32) {
    absl::StrAppend(&op_code,
                    "    k_idx_last += 4;\n    v_idx_last += ", v_stride_s,
                    ";\n");
  }
  op_code += "\n  }\n\n  if (tid == 0) {\n";
  for (int h = 0; h < heads; ++h) {
    absl::StrAppend(&op_code, "    s_m[", h, "][simd_id] = m_prev_", h,
                    ";\n    s_l[", h, "][simd_id] = l_prev_", h, ";\n");
  }
  op_code += "  }\n";
  for (int h = 0; h < heads; ++h) {
    absl::StrAppend(&op_code, "  s_acc[", h, "][tid][simd_id] = out_acc_", h,
                    "_0;\n");
  }
  op_code += "\n  ucl::SyncThreads<WorkGroup, Local>();\n\n";

  for (int h = 0; h < heads; ++h) {
    const int owner_wave = h % num_simd_groups;
    absl::StrAppend(
        &op_code, "  if (simd_id == ", owner_wave,
        ") {\n    bool valid_w = (tid < $NSG) && (s_l[", h,
        "][tid] > 0.0f);\n    float m_val = valid_w ? s_m[", h,
        "][tid] : -1.0e30f;\n    float global_m = ucl::WaveMax(m_val);\n"
        "    float sc = valid_w ? exp2((s_m[",
        h,
        "][tid] - global_m) * 1.4426950408889634f) : 0.0f;\n"
        "    float l_term = valid_w ? (sc * s_l[",
        h, "][tid]) : 0.0f;\n    float l_total = ucl::WaveSum(l_term);\n");
    if (splits > 1) {
      absl::StrAppend(
          &op_code, "    if (tid < $NSG) {\n      s_w[", h,
          "][tid] = sc;\n    }\n    if (tid == 0) {\n"
          "      args.dst::type part_ml = ucl::Convert<args.dst::type>("
          "float4(global_m, l_total, 0.0f, 0.0f));\n"
          "      args.dst.Write(part_ml, X_split, ",
          head_expr(h), ", ", slices, ");\n    }\n  }\n");
    } else {
      absl::StrAppend(
          &op_code,
          "    float inv_l = (l_total > 0.0f) ? (1.0f / l_total) : 0.0f;\n"
          "    if (tid < $NSG) {\n      s_w[",
          h, "][tid] = sc * inv_l;\n    }\n  }\n");
    }
  }
  op_code += "\n  ucl::SyncThreads<WorkGroup, Local>();\n";

  // Build the cross-wave weighted reduction tree for head `h`
  // (`num_simd_groups` is an even power of two).
  auto build_wave_reduce_code = [num_simd_groups](int h) -> std::string {
    std::string wave_reduce_code;
    std::vector<std::string> terms;
    for (int i = 0; i + 1 < num_simd_groups; i += 2) {
      const std::string name = absl::StrCat("acc", i / 2);
      absl::StrAppend(&wave_reduce_code, "    float4 ", name, " = fma(s_w[", h,
                      "][", i, "], s_acc[", h, "][tid][", i, "], s_w[", h, "][",
                      i + 1, "] * s_acc[", h, "][tid][", i + 1, "]);\n");
      terms.push_back(name);
    }
    for (int level = 0; terms.size() > 1; ++level) {
      std::vector<std::string> next;
      for (size_t i = 0; i + 1 < terms.size(); i += 2) {
        const std::string name = absl::StrCat("sum", level, "_", i / 2);
        absl::StrAppend(&wave_reduce_code, "    float4 ", name, " = ", terms[i],
                        " + ", terms[i + 1], ";\n");
        next.push_back(name);
      }
      terms = std::move(next);
    }
    absl::StrAppend(&wave_reduce_code, "    float4 final_acc = ", terms[0],
                    ";\n");
    return wave_reduce_code;
  };

  for (int r = 0; r < slices_per_lane; ++r) {
    if (r > 0) {
      op_code += "  ucl::SyncThreads<WorkGroup, Local>();\n";
      for (int h = 0; h < heads; ++h) {
        absl::StrAppend(&op_code, "  s_acc[", h, "][tid][simd_id] = out_acc_",
                        h, "_", r, ";\n");
      }
      op_code += "  ucl::SyncThreads<WorkGroup, Local>();\n";
    }
    const std::string slice_expr =
        r == 0 ? "tid" : absl::StrCat("tid + ", r * 32);
    for (int h = 0; h < heads; ++h) {
      const int owner_wave = h % num_simd_groups;
      const std::string wave_reduce_code = build_wave_reduce_code(h);
      const std::string h_str = head_expr(h);
      absl::StrAppend(&op_code, "  if (simd_id == ", owner_wave, ") {\n",
                      wave_reduce_code, "    int s_out = ", slice_expr,
                      ";\n    if (s_out < args.slices) {\n");
      op_code +=
          "      args.dst::type res_value = "
          "ucl::Convert<args.dst::type>(final_acc);\n";
      if (splits > 1) {
        absl::StrAppend(&op_code, "      args.dst.Write(res_value, X_split, ",
                        h_str, ", s_out);\n");
      } else if (is_flattened_dst) {
        absl::StrAppend(&op_code, "      int out_slice = (", h_str, ") * ",
                        slices, " + s_out;\n");
        op_code += "      args.dst.Write(res_value, X, 0, out_slice);\n";
      } else {
        absl::StrAppend(&op_code, "      args.dst.Write(res_value, X, ", h_str,
                        ", s_out);\n");
      }
      op_code += "    }\n  }\n";
    }
  }

  op_code += "}\n";
  return absl::StrReplaceAll(
      op_code, {{"$NSG", absl::StrCat(num_simd_groups)},
                {"$WG_THREADS", absl::StrCat(32 * num_simd_groups)},
                {"$MROW", mask_row}});
}

// Repeats `code` once per query head of a work-group Flash-Decode kernel, with
// "$g" replaced by the index of the head within the work group.
std::string RepeatPerHead(int heads, absl::string_view code) {
  std::string out;
  for (int g = 0; g < heads; ++g) {
    absl::StrAppend(&out, absl::StrReplaceAll(code, {{"$g", absl::StrCat(g)}}));
  }
  return out;
}

// Code of the work-group Flash-Decode kernels that reads the active token count
// from `params` (component `args.src_end_ch_index`) and, when it is in range,
// stores it in `active_tokens` and sets `has_active_tokens`.
constexpr absl::string_view kFlashDecodeActiveTokensFromParamsCode = R"(
  {
    int param_slice = args.src_end_ch_index / 4;
    int param_comp = args.src_end_ch_index % 4;
    float4 p_vec = ucl::Convert<float4>(args.params.Read(0, 0, param_slice, 0));
    float p_raw = p_vec.x;
    if (param_comp == 1) {
      p_raw = p_vec.y;
    } else if (param_comp == 2) {
      p_raw = p_vec.z;
    } else if (param_comp == 3) {
      p_raw = p_vec.w;
    }
    int param_val = ucl::Convert<int>(p_raw);
    has_active_tokens = param_val > 0 && param_val <= args.cache_size;
    if (has_active_tokens) {
      active_tokens = param_val;
    }
  }
)";

// Code of the work-group Flash-Decode kernels that applies the softcap and the
// mask, if any, to the scores `d$g` of key `key` of every query head.
std::string FlashDecodeScoreEpilogueCode(int heads, bool has_softcap,
                                         bool has_mask, bool is_bool_mask,
                                         int mask_width) {
  std::string c;
  if (has_softcap) {
    absl::StrAppend(
        &c,
        RepeatPerHead(
            heads, "        d$g = args.softcap * tanh(d$g / args.softcap);\n"));
  }
  if (!has_mask) {
    return c;
  }
  const std::string mask_row = mask_width == 1 ? "0" : "X";
  if (is_bool_mask) {
    // Masked keys get the score of the keys outside the split. Comparing the
    // mask converted to float and clearing `valid` instead attended to the
    // masked keys on Adreno 830.
    absl::StrAppend(
        &c, "        bool4 mask_vec = args.mask.Read<bool>(", mask_row,
        R"(, 0, key / 4);
        int mask_comp = key % 4;
        int mask_val = ucl::Convert<int>(mask_vec.x);
        if (mask_comp == 1) {
          mask_val = ucl::Convert<int>(mask_vec.y);
        } else if (mask_comp == 2) {
          mask_val = ucl::Convert<int>(mask_vec.z);
        } else if (mask_comp == 3) {
          mask_val = ucl::Convert<int>(mask_vec.w);
        }
)",
        RepeatPerHead(heads, "        if (mask_val == 0) d$g = -1.0e30f;\n"));
  } else {
    absl::StrAppend(&c,
                    "        float4 mask_vec = "
                    "ucl::Convert<float4>(args.mask.Read(",
                    mask_row, R"(, 0, key / 4));
        int mask_comp = key % 4;
        float mask_val = mask_vec.x;
        if (mask_comp == 1) {
          mask_val = mask_vec.y;
        } else if (mask_comp == 2) {
          mask_val = mask_vec.z;
        } else if (mask_comp == 3) {
          mask_val = mask_vec.w;
        }
)",
                    RepeatPerHead(heads, "        d$g += mask_val;\n"));
  }
  return c;
}

// Code of the work-group Flash-Decode kernels that adds the values of the keys
// of the current chunk, weighted by their probabilities `p_local[$g * chunk +
// key - base]`, to the output accumulators `acc$g`. Work item `tid` handles
// channel slice `slice` of every `key_groups`-th block of 4 keys starting at
// block `key_group`.
std::string FlashDecodeValueAccumulationCode(int heads, int chunk,
                                             int v_stride_block,
                                             int key_groups) {
  return absl::StrCat(
      R"(
    // Probability-weighted values, 4 keys per block.
    int n_blocks = (min()",
      chunk, R"(, key_end - base) + 3) / 4;
    int v_idx = v_head + (base / 4 + key_group) * )",
      v_stride_block, R"(;
    for (int b = key_group; b < n_blocks; b += )",
      key_groups, R"() {
      float4 v0 = ucl::Convert<float4>(args.v.Read(v_idx));
      float4 v1 = ucl::Convert<float4>(args.v.Read(v_idx + 1));
      float4 v2 = ucl::Convert<float4>(args.v.Read(v_idx + 2));
      float4 v3 = ucl::Convert<float4>(args.v.Read(v_idx + 3));
      // Cache entries past active_tokens may be unwritten; their probability
      // is 0, but 0 * NaN would still poison the accumulator.
      int block_key = base + b * 4;
      if (block_key + 4 > active_tokens) {
        if (block_key + 1 >= active_tokens) v1 = ucl::Init<float4>(0.0f);
        if (block_key + 2 >= active_tokens) v2 = ucl::Init<float4>(0.0f);
        if (block_key + 3 >= active_tokens) v3 = ucl::Init<float4>(0.0f);
      }
)",
      RepeatPerHead(heads,
                    absl::StrCat("      {\n        int p_idx = $g * ", chunk,
                                 " + b * 4;\n        acc$g += p_local[p_idx] * "
                                 "v0 + p_local[p_idx + 1] * v1 + p_local[p_idx "
                                 "+ 2] * v2 + p_local[p_idx + 3] * v3;\n      "
                                 "}\n")),
      "      v_idx += ", key_groups * v_stride_block, ";\n    }\n");
}

// Code of the work-group Flash-Decode kernels that writes the key-group sum
// `sum` of channel slice `tid` of head `g` of the work group: with one split,
// normalized by `l_total<g>`; otherwise unnormalized, plus the running maximum
// `m_run<g>` and normalizer `l_total<g>` of the split, which
// `FusedFlashDecodeCombineOp` merges.
std::string FlashDecodeResultWriteCode(int g, int splits, int slices,
                                       bool is_flattened_dst) {
  const std::string head = absl::StrCat("head0 + ", g);
  if (splits > 1) {
    const std::string part_row =
        absl::StrCat("X * ", splits, " + split, ", head);
    return absl::StrCat(
        "    args.dst::type part_sum = ucl::Convert<args.dst::type>(sum);\n"
        "    args.dst.Write(part_sum, ",
        part_row, ", tid);\n", "    if (tid == 0) {\n",
        "      float4 ml = ucl::Init<float4>(m_run", g, ", l_total", g,
        ", 0.0f, 0.0f);\n"
        "      args.dst::type part_ml = ucl::Convert<args.dst::type>(ml);\n"
        "      args.dst.Write(part_ml, ",
        part_row, ", ", slices, ");\n", "    }\n");
  }
  return absl::StrCat(
      "    float inv_l = l_total", g, " > 0.0f ? 1.0f / l_total", g,
      " : 0.0f;\n    float4 res = sum * inv_l;\n"
      "    args.dst::type res_value = ucl::Convert<args.dst::type>(res);\n",
      is_flattened_dst ? absl::StrCat("    args.dst.Write(res_value, X, 0, (",
                                      head, ") * ", slices, " + tid);\n")
                       : absl::StrCat("    args.dst.Write(res_value, X, ", head,
                                      ", tid);\n"));
}

// Generates the work-group local-memory reduction and GQA split-K Flash-Decode
// kernel source.
//
// One work group handles one query token, `heads` query heads that share a
// K/V head (up to `max_heads_per_work_group`, so K/V elements are reused
// across GQA sibling heads) and one split of the keys. It walks its keys in
// chunks with an online softmax:
// 1. Each work item computes the full dot products of its keys against the
//    query heads of the work group, reading K slice by slice so that
//    consecutive work items read consecutive keys.
// 2. The work group reduces the chunk maximum and rescales the running sum and
//    the output accumulators.
// 3. The work items are remapped to (channel slice, key group) pairs to
//    accumulate the probability-weighted values, which reads V contiguously.
// Finally the key groups are reduced in local memory. With a single split the
// result is normalized and written out; otherwise every split writes its
// unnormalized output, running maximum and softmax normalizer, and
// `FusedFlashDecodeCombineOp` merges the splits.
//
// The kernel runs on OpenCL, Metal and WebGPU, so the code only uses
// constructs the WebGPU WGSL preprocessor converts: no C-style casts, and
// conditional expressions only as the whole right-hand side of an assignment.
std::string GenerateWorkGroupFlashDecodeCode(
    const ::ml_drift::GpuInfo& gpu_info, const FlashDecodeConfig& config,
    int slices, int group_size, int cache_size, int k_stride_head,
    int k_stride_slice, int v_stride_head, int v_stride_block, bool has_mask,
    bool is_bool_mask, int mask_width, bool has_param, bool is_causal,
    bool is_single_query, bool has_softcap, bool is_flattened_dst) {
  const int reduce_threads = config.tuning.reduce_threads;
  const int threads = config.tuning.threads;
  const int heads = config.heads;
  const int splits = config.splits;
  const int key_groups = threads / slices;
  // Keys scored by each work item per chunk: enough for the keys of a split,
  // but at most `MaxFlashDecodeKeysPerThread`, which the local memory budget
  // in `FlashDecodeLocalMemoryBytes` assumes.
  const int max_keys_per_thread =
      MaxFlashDecodeKeysPerThread(config.tuning, heads);
  const int split_keys = (cache_size + splits - 1) / splits;
  const int keys_per_thread =
      std::clamp((split_keys + threads - 1) / threads, 1, max_keys_per_thread);
  const int chunk = threads * keys_per_thread;

  auto per_head = [heads](absl::string_view code) {
    return RepeatPerHead(heads, code);
  };
  // Reduces the per-work-item `<value>$g` over the work group into
  // `<result>$g`, which the caller declares and every work item can read
  // afterwards.
  auto reduce = [&](absl::string_view value, absl::string_view result,
                    bool is_sum) {
    auto combine = [is_sum](absl::string_view a, absl::string_view b) {
      return is_sum ? absl::StrCat(a, " + ", b)
                    : absl::StrCat("max(", a, ", ", b, ")");
    };
    const std::string stage1 = per_head(absl::StrCat(
        "      float r$g = red_local[$g * ", threads, " + tid];\n",
        "      for (int i = 1; i < ", threads / reduce_threads, "; ++i) {\n",
        "        r$g = ",
        combine("r$g", absl::StrCat("red_local[$g * ", threads, " + i * ",
                                    reduce_threads, " + tid]")),
        ";\n      }\n      red2_local[$g * ", reduce_threads,
        " + tid] = r$g;\n"));
    const std::string stage2 = per_head(absl::StrCat(
        "    ", result, "$g = red2_local[$g * ", reduce_threads, "];\n",
        "    for (int i = 1; i < ", reduce_threads, "; ++i) {\n", "      ",
        result, "$g = ",
        combine(absl::StrCat(result, "$g"),
                absl::StrCat("red2_local[$g * ", reduce_threads, " + i]")),
        ";\n    }\n"));
    return absl::StrCat(
        per_head(absl::StrCat("    red_local[$g * ", threads,
                              " + tid] = ", value, "$g;\n")),
        "    ucl::SyncThreads<WorkGroup, Local>();\n    if (tid < ",
        reduce_threads, ") {\n", stage1,
        "    }\n    ucl::SyncThreads<WorkGroup, Local>();\n", stage2);
  };

  // The code is generated for exactly `threads` work items per work group.
  // Declaring that size on OpenCL lets the compiler budget registers for it;
  // otherwise Adreno may cap the work-group size of the kernel below
  // `threads`.
  std::string c;
  if (gpu_info.IsApiOpenCl()) {
    c = absl::StrCat("__attribute__((reqd_work_group_size(", threads,
                     ", 1, 1)))\n");
  }
  absl::StrAppend(&c, R"(MAIN_FUNCTION($0) {
  int tid = ucl::GetLocalId<0>();
  int head0 = ucl::GetGroupId<1>() * )",
                  heads, R"(;
  int kv_head = head0 / )",
                  group_size, R"(;
  int X = ucl::GetGroupId<2>() / )",
                  splits, R"(;
  int split = ucl::GetGroupId<2>() % )",
                  splits, R"(;
  __local float4 q_local[)",
                  heads * slices, R"(];
  __local float p_local[)",
                  heads * chunk, R"(];
  __local float red_local[)",
                  heads * threads, R"(];
  __local float red2_local[)",
                  heads * reduce_threads, R"(];
  __local float4 acc_local[)",
                  threads, R"(];
  for (int i = tid; i < )",
                  heads * slices, "; i += ", threads, R"() {
    q_local[i] = ucl::Convert<float4>(args.q.Read(X, head0 + i / )",
                  slices, ", i % ", slices, R"());
  }
  int active_tokens = args.cache_size;
  bool has_active_tokens = false;
)");

  if (has_param) {
    absl::StrAppend(&c, kFlashDecodeActiveTokensFromParamsCode);
  }
  if (!has_mask && is_causal) {
    absl::StrAppend(
        &c, GenerateImplicitCausalBoundCode(has_param, is_single_query));
  }

  absl::StrAppend(&c, per_head(R"(
  float m_run$g = -1.0e30f;
  float l_part$g = 0.0f;
  float4 acc$g = ucl::Init<float4>(0.0f);)"),
                  R"(
  int slice = tid % )",
                  slices, R"(;
  int key_group = tid / )",
                  slices, R"(;
  int k_head = kv_head * )",
                  k_stride_head, R"(;
  int v_head = kv_head * )",
                  v_stride_head, R"( + slice * 4;
  // Keys of this split, in whole blocks of 4 keys.
  int split_keys = ((active_tokens + )",
                  splits - 1, ") / ", splits, R"( + 3) / 4 * 4;
  int key_begin = split * split_keys;
  int key_end = min(active_tokens, key_begin + split_keys);
  ucl::SyncThreads<WorkGroup, Local>();

  for (int base = key_begin; base < key_end; base += )",
                  chunk, R"() {
)");
  // Scores of the keys base + r * threads + tid.
  for (int r = 0; r < keys_per_thread; ++r) {
    absl::StrAppend(
        &c, per_head(absl::StrCat("    float s", r, "_$g;\n")),
        "    {\n      int key = base + ", r * threads, " + tid;\n",
        per_head("      float d$g = 0.0f;\n"), R"(
      bool valid = key < key_end;
      if (valid) {
        int k_idx = k_head + key;
        for (int sl = 0; sl < )",
        slices, R"(; ++sl) {
          float4 kv = ucl::Convert<float4>(args.k.Read(k_idx));
)",
        per_head(absl::StrCat("          d$g += dot(q_local[$g * ", slices,
                              " + sl], kv);\n")),
        "          k_idx += ", k_stride_slice, ";\n        }\n",
        FlashDecodeScoreEpilogueCode(heads, has_softcap, has_mask, is_bool_mask,
                                     mask_width),
        "      }\n",
        per_head(absl::StrCat("      s", r, "_$g = valid ? d$g : -1.0e30f;\n")),
        "    }\n");
  }

  // Chunk maximum, rescaling and probabilities.
  absl::StrAppend(&c, per_head("    float tmax$g = s0_$g;\n"));
  for (int r = 1; r < keys_per_thread; ++r) {
    absl::StrAppend(
        &c, per_head(absl::StrCat("    tmax$g = max(tmax$g, s", r, "_$g);\n")));
  }
  absl::StrAppend(&c, per_head("    float cmax$g;\n"),
                  reduce("tmax", "cmax", /*is_sum=*/false), per_head(R"(
    float m_new$g = max(m_run$g, cmax$g);
    float alpha$g = exp(m_run$g - m_new$g);
    m_run$g = m_new$g;
    float psum$g = 0.0f;
)"));
  for (int r = 0; r < keys_per_thread; ++r) {
    absl::StrAppend(
        &c, per_head(absl::StrCat(
                "    {\n      float p = s", r, "_$g > -1.0e29f ? exp(s", r,
                "_$g - m_new$g) : 0.0f;\n      p_local[$g * ", chunk, " + ",
                r * threads, " + tid] = p;\n      psum$g += p;\n    }\n")));
  }
  absl::StrAppend(&c, per_head("    l_part$g = l_part$g * alpha$g + psum$g;\n"),
                  "    ucl::SyncThreads<WorkGroup, Local>();\n",
                  per_head("    acc$g *= alpha$g;\n"),
                  FlashDecodeValueAccumulationCode(heads, chunk, v_stride_block,
                                                   key_groups),
                  "  }\n\n  // Softmax normalizer.\n",
                  per_head("  float l_total$g;\n"),
                  reduce("l_part", "l_total", /*is_sum=*/true));

  // Key-group reduction and output.
  for (int g = 0; g < heads; ++g) {
    absl::StrAppend(
        &c, "  acc_local[tid] = acc", g, R"(;
  ucl::SyncThreads<WorkGroup, Local>();
  if (tid < )",
        slices, R"() {
    float4 sum = acc_local[tid];
    for (int i = 1; i < )",
        key_groups, R"(; ++i) {
      sum += acc_local[i * )",
        slices, R"( + tid];
    }
)",
        FlashDecodeResultWriteCode(g, splits, slices, is_flattened_dst),
        "  }\n");
    if (g + 1 < heads) {
      absl::StrAppend(&c, "  ucl::SyncThreads<WorkGroup, Local>();\n");
    }
  }
  absl::StrAppend(&c, "}\n");
  return c;
}

// Generates the SIMD-group variant of the work-group Flash-Decode kernel
// (`FlashDecodeTuning::simd_work_group`), for GPUs with fixed 32-lane SIMD
// groups. Like `GenerateWorkGroupFlashDecodeCode`, one work group handles one
// query token, `heads` query heads that share a K/V head and one split of the
// keys, and walks the keys in chunks with an online softmax. It differs in
// how it uses the work items and local memory:
// 1. Each chunk holds `threads` keys. Every key is scored by `lanes_per_key`
//    adjacent lanes, each over 1 / `lanes_per_key` of the channel slices,
//    whose partial dot products are combined with shuffles, which shortens the
//    serial chain of K reads of a work item. The raw scores go straight to
//    local memory instead of registers.
// 2. The chunk maximum and the softmax normalizer use SIMD-group reductions
//    and a local array of one value per SIMD group and head, and every work
//    item then turns one score per head into a probability.
// 3. The probability-weighted values are accumulated as in the portable
//    kernel, and the output accumulators are reduced across key groups through
//    the score buffer when it is large enough
//    (`SimdWorkGroupAccumulatorsReuseScores`).
// Keeping `q_local` in `float4` avoids overflowing F32 queries whose channels
// exceed the F16 maximum while still needing only half the local memory of the
// portable kernel (`FlashDecodeLocalMemoryBytes`), so two work groups fit in
// 32 KB on an Apple GPU core.
std::string GenerateSimdWorkGroupFlashDecodeCode(
    const FlashDecodeConfig& config, int slices, int group_size,
    int k_stride_head, int k_stride_slice, int v_stride_head,
    int v_stride_block, bool has_mask, bool is_bool_mask, int mask_width,
    bool has_param, bool is_causal, bool is_single_query, bool has_softcap,
    bool is_flattened_dst) {
  const int threads = config.tuning.threads;
  const int lanes_per_key = config.tuning.lanes_per_key;
  const int heads = config.heads;
  const int splits = config.splits;
  const int key_groups = threads / slices;
  const int chunk = threads;
  const int simd_groups = threads / 32;
  const int keys_per_pass = threads / lanes_per_key;
  const int part_slices = slices / lanes_per_key;
  const bool reuse_scores = SimdWorkGroupAccumulatorsReuseScores(heads);
  auto per_head = [heads](absl::string_view code) {
    return RepeatPerHead(heads, code);
  };

  std::string c = absl::StrCat(R"(MAIN_FUNCTION($0) {
  int tid = ucl::GetLocalId<0>();
  int lane = tid % 32;
  int simd_group = tid / 32;
  int head0 = ucl::GetGroupId<1>() * )",
                               heads, R"(;
  int kv_head = head0 / )",
                               group_size, R"(;
  int X = ucl::GetGroupId<2>() / )",
                               splits, R"(;
  int split = ucl::GetGroupId<2>() % )",
                               splits, R"(;
  __local float4 q_local[)",
                               heads * slices, R"(];
  __local float p_local[)",
                               heads * chunk, R"(];
  __local float max_local[)",
                               heads * simd_groups, R"(];
  __local float sum_local[)",
                               heads * simd_groups, "];\n");
  if (!reuse_scores) {
    absl::StrAppend(&c, "  __local float4 acc_local[", threads, "];\n");
  }
  absl::StrAppend(&c, "  for (int i = tid; i < ", heads * slices,
                  "; i += ", threads, R"() {
    q_local[i] = ucl::Convert<float4>(args.q.Read(X, head0 + i / )",
                  slices, ", i % ", slices, R"());
  }
  int active_tokens = args.cache_size;
  bool has_active_tokens = false;
)");
  if (has_param) {
    absl::StrAppend(&c, kFlashDecodeActiveTokensFromParamsCode);
  }
  if (!has_mask && is_causal) {
    absl::StrAppend(
        &c, GenerateImplicitCausalBoundCode(has_param, is_single_query));
  }
  absl::StrAppend(&c, per_head(R"(
  float m_run$g = -1.0e30f;
  float l_part$g = 0.0f;
  float4 acc$g = ucl::Init<float4>(0.0f);)"),
                  R"(
  int slice = tid % )",
                  slices, R"(;
  int key_group = tid / )",
                  slices, R"(;
  int k_head = kv_head * )",
                  k_stride_head, R"(;
  int v_head = kv_head * )",
                  v_stride_head, R"( + slice * 4;
  int key_part = tid % )",
                  lanes_per_key, R"(;
  int key_lane = tid / )",
                  lanes_per_key, R"(;
  // Keys of this split, in whole blocks of 4 keys.
  int split_keys = ((active_tokens + )",
                  splits - 1, ") / ", splits, R"( + 3) / 4 * 4;
  int key_begin = split * split_keys;
  int key_end = min(active_tokens, key_begin + split_keys);
  ucl::SyncThreads<WorkGroup, Local>();

  for (int base = key_begin; base < key_end; base += )",
                  chunk, ") {\n", per_head("    float tmax$g = -1.0e30f;\n"));
  // Pass r scores keys base + r * keys_per_pass + key_lane: lane part
  // `key_part` of the key reads channel slices [key_part * part_slices,
  // (key_part + 1) * part_slices). When `lanes_per_key == 1` and a tail chunk
  // has at most `threads / 4` remaining keys, 4 adjacent lanes cooperate on
  // each remaining key to shorten the serial slice loop by 4x.
  const bool cooperative_tail =
      lanes_per_key == 1 && threads % 4 == 0 && slices % 4 == 0;
  if (cooperative_tail) {
    const int tail_keys = threads / 4;
    const int tail_slices = slices / 4;
    absl::StrAppend(
        &c, "    if (key_end - base <= ", tail_keys, R"() {
      int t_part = tid % 4;
      int t_lane = tid / 4;
      int key = base + t_lane;
)",
        per_head("      float d$g = 0.0f;\n"),
        R"(      bool valid = key < key_end;
      if (valid) {
        int k_idx = k_head + key + t_part * )",
        tail_slices * k_stride_slice, R"(;
        int q_idx = t_part * )",
        tail_slices, R"(;
        for (int sl = 0; sl < )",
        tail_slices, R"(; ++sl) {
          float4 kv = ucl::Convert<float4>(args.k.Read(k_idx));
)",
        per_head(absl::StrCat("          d$g += dot(q_local[$g * ", slices,
                              " + q_idx + sl], kv);\n")),
        "          k_idx += ", k_stride_slice, ";\n        }\n      }\n",
        per_head("      d$g += ucl::WaveShuffleXor(d$g, 1);\n"
                 "      d$g += ucl::WaveShuffleXor(d$g, 2);\n"),
        "      if (t_part == 0 && valid) {\n",
        FlashDecodeScoreEpilogueCode(heads, has_softcap, has_mask, is_bool_mask,
                                     mask_width),
        "      }\n",
        per_head(absl::StrCat(
            "      float s$g = (t_part == 0 && valid) ? d$g : -1.0e30f;\n"
            "      tmax$g = max(tmax$g, s$g);\n"
            "      p_local[$g * ",
            chunk, " + t_part * ", tail_keys, " + t_lane] = s$g;\n")),
        "    } else {\n");
  }
  for (int r = 0; r < lanes_per_key; ++r) {
    absl::StrAppend(&c, "    {\n      int key = base + ", r * keys_per_pass,
                    " + key_lane;\n", per_head("      float d$g = 0.0f;\n"),
                    R"(      bool valid = key < key_end;
      if (valid) {
        int k_idx = k_head + key + key_part * )",
                    part_slices * k_stride_slice, R"(;
        int q_idx = key_part * )",
                    part_slices, R"(;
        for (int sl = 0; sl < )",
                    part_slices, R"(; ++sl) {
          float4 kv = ucl::Convert<float4>(args.k.Read(k_idx));
)",
                    per_head(absl::StrCat("          d$g += dot(q_local[$g * ",
                                          slices, " + q_idx + sl], kv);\n")),
                    "          k_idx += ", k_stride_slice,
                    ";\n        }\n      }\n");
    for (int offset = 1; offset < lanes_per_key; offset *= 2) {
      absl::StrAppend(
          &c, per_head(absl::StrCat("      d$g += ucl::WaveShuffleXor(d$g, ",
                                    offset, ");\n")));
    }
    absl::StrAppend(
        &c, "      if (valid) {\n",
        FlashDecodeScoreEpilogueCode(heads, has_softcap, has_mask, is_bool_mask,
                                     mask_width),
        "      }\n",
        per_head("      float s$g = valid ? d$g : -1.0e30f;\n"
                 "      tmax$g = max(tmax$g, s$g);\n"),
        "      if (key_part == 0) {\n",
        per_head(absl::StrCat("        p_local[$g * ", chunk, " + ",
                              r * keys_per_pass, " + key_lane] = s$g;\n")),
        "      }\n    }\n");
  }
  if (cooperative_tail) {
    absl::StrAppend(&c, "    }\n");
  }
  // Chunk maximum, rescaling and probabilities. The barrier after `max_local`
  // also makes the scores in `p_local` visible to every work item.
  absl::StrAppend(
      &c, per_head("    tmax$g = ucl::WaveMax(tmax$g);\n"),
      "    if (lane == 0) {\n",
      per_head(absl::StrCat("      max_local[$g * ", simd_groups,
                            " + simd_group] = tmax$g;\n")),
      "    }\n    ucl::SyncThreads<WorkGroup, Local>();\n",
      per_head(absl::StrCat(
          "    float cmax$g = max_local[$g * ", simd_groups, "];\n",
          "    for (int i = 1; i < ", simd_groups, "; ++i) {\n",
          "      cmax$g = max(cmax$g, max_local[$g * ", simd_groups,
          " + i]);\n", "    }\n", "    float m_new$g = max(m_run$g, cmax$g);\n",
          "    float alpha$g = exp(m_run$g - m_new$g);\n",
          "    m_run$g = m_new$g;\n", "    {\n",
          "      float s = p_local[$g * ", chunk, " + tid];\n",
          "      float p = s > -1.0e29f ? exp(s - m_new$g) : 0.0f;\n",
          "      p_local[$g * ", chunk, " + tid] = p;\n",
          "      l_part$g = l_part$g * alpha$g + p;\n", "    }\n")),
      "    ucl::SyncThreads<WorkGroup, Local>();\n",
      per_head("    acc$g *= alpha$g;\n"),
      FlashDecodeValueAccumulationCode(heads, chunk, v_stride_block,
                                       key_groups),
      R"(    // The next chunk overwrites p_local and max_local.
    ucl::SyncThreads<WorkGroup, Local>();
  }

  // Softmax normalizer.
)",
      per_head("  l_part$g = ucl::WaveSum(l_part$g);\n"),
      "  if (lane == 0) {\n",
      per_head(absl::StrCat("    sum_local[$g * ", simd_groups,
                            " + simd_group] = l_part$g;\n")),
      "  }\n  ucl::SyncThreads<WorkGroup, Local>();\n",
      per_head(absl::StrCat("  float l_total$g = sum_local[$g * ", simd_groups,
                            "];\n", "  for (int i = 1; i < ", simd_groups,
                            "; ++i) {\n", "    l_total$g += sum_local[$g * ",
                            simd_groups, " + i];\n", "  }\n")));

  // Key-group reduction and output, batching heads through `p_local` when
  // `reuse_scores` holds (`tid < slices` already has key_group 0 in `acc<g>`).
  if (key_groups == 1) {
    for (int g = 0; g < heads; ++g) {
      absl::StrAppend(
          &c, "  if (tid < ", slices, ") {\n    float4 sum = acc", g, ";\n",
          FlashDecodeResultWriteCode(g, splits, slices, is_flattened_dst),
          "  }\n");
    }
  } else if (reuse_scores) {
    const int rem_threads = threads - slices;
    const int batch_heads =
        std::min(heads, std::max(1, (heads * chunk) / (rem_threads * 4)));
    for (int g0 = 0; g0 < heads; g0 += batch_heads) {
      const int g_end = std::min(heads, g0 + batch_heads);
      absl::StrAppend(&c, "  if (tid >= ", slices, ") {\n");
      for (int g = g0; g < g_end; ++g) {
        absl::StrAppend(&c, "    {\n      int a = (",
                        (g - g0) * rem_threads - slices, " + tid) * 4;\n",
                        "      p_local[a] = acc", g,
                        ".x;\n      p_local[a + 1] = acc", g,
                        ".y;\n      p_local[a + 2] = acc", g,
                        ".z;\n      p_local[a + 3] = acc", g, ".w;\n    }\n");
      }
      absl::StrAppend(&c,
                      "  }\n  ucl::SyncThreads<WorkGroup, Local>();\n"
                      "  if (tid < ",
                      slices, ") {\n");
      for (int g = g0; g < g_end; ++g) {
        absl::StrAppend(&c, "    {\n      float4 sum = acc", g,
                        ";\n      for (int i = 1; i < ", key_groups,
                        "; ++i) {\n        int a = (", (g - g0) * rem_threads,
                        " + (i - 1) * ", slices, " + tid) * 4;\n",
                        "        sum += ucl::Init<float4>(p_local[a], "
                        "p_local[a + 1], p_local[a + 2], p_local[a + 3]);\n"
                        "      }\n",
                        FlashDecodeResultWriteCode(g, splits, slices,
                                                   is_flattened_dst),
                        "    }\n");
      }
      absl::StrAppend(&c, "  }\n");
      if (g_end < heads) {
        absl::StrAppend(&c, "  ucl::SyncThreads<WorkGroup, Local>();\n");
      }
    }
  } else {
    for (int g = 0; g < heads; ++g) {
      absl::StrAppend(
          &c, "  acc_local[tid] = acc", g, ";\n",
          "  ucl::SyncThreads<WorkGroup, Local>();\n", "  if (tid < ", slices,
          ") {\n", "    float4 sum = acc_local[tid];\n",
          "    for (int i = 1; i < ", key_groups, "; ++i) {\n",
          "      sum += acc_local[i * ", slices, " + tid];\n", "    }\n",
          FlashDecodeResultWriteCode(g, splits, slices, is_flattened_dst),
          "  }\n");
      if (g + 1 < heads) {
        absl::StrAppend(&c, "  ucl::SyncThreads<WorkGroup, Local>();\n");
      }
    }
  }
  absl::StrAppend(&c, "}\n");
  return c;
}

// Creates the fused Flash-Decode kernel for a config that
// `IsSupportedFlashDecode` accepts. Returns an error, instead of a kernel the
// device would reject, if the work-group kernel exceeds the local memory
// budget.
absl::StatusOr<std::unique_ptr<::ml_drift::GPUOperation>>
CreateFusedFlashDecodeSdpa(const ::ml_drift::GpuInfo& gpu_info,
                           const ::ml_drift::TensorDescriptor& q_desc,
                           const ::ml_drift::TensorDescriptor& k_desc,
                           const ::ml_drift::TensorDescriptor& v_desc,
                           const ::ml_drift::TensorDescriptor* mask_desc,
                           const ::ml_drift::TensorDescriptor* param_desc,
                           const ::ml_drift::TensorDescriptor& dst_desc,
                           const SdpaTransposedAttributes& attr,
                           bool is_flattened_dst,
                           const FlashDecodeConfig& config) {
  const int slices = q_desc.GetBHWCShape().c / 4;
  if (!config.use_wave_simd) {
    const int local_memory_bytes =
        FlashDecodeLocalMemoryBytes(config.tuning, config.heads, slices);
    if (local_memory_bytes > config.tuning.local_memory_bytes) {
      return absl::InternalError(absl::StrCat(
          "The work-group Flash-Decode SDPA kernel needs ", local_memory_bytes,
          " bytes of local memory for ", config.heads,
          " query head(s) of head dim ", slices * 4,
          " per work group, more than the ", config.tuning.local_memory_bytes,
          " bytes the device allows. IsSupportedFlashDecode should have "
          "rejected this config."));
    }
  }
  const int q_heads = q_desc.GetBHWCShape().h;
  const int kv_heads = k_desc.GetBHWCShape().h;
  const int group_size =
      (kv_heads > 0 && q_heads >= kv_heads && (q_heads % kv_heads == 0))
          ? (q_heads / kv_heads)
          : 1;
  const int cache_size = k_desc.GetBHWCShape().w;
  // Packed K: [kv_head][slice][key], one vector of 4 channels per key.
  // Packed V: [kv_head][key / 4][slice][key % 4], one vector of 4 channels per
  // key, so the 4 keys of a block are adjacent for every slice.
  const int cache_slices = (cache_size + 3) / 4;
  const int k_stride_slice = cache_slices * 4;
  const int k_stride_head = slices * k_stride_slice;
  const int v_stride_block = slices * 4;
  const int v_stride_head = cache_slices * v_stride_block;

  const ::ml_drift::int3 work_group_size =
      config.use_wave_simd
          ? ::ml_drift::int3(1, 32, config.tuning.num_simd_groups)
          : ::ml_drift::int3(config.tuning.threads, 1, 1);
  const int head_groups = q_heads / config.heads;
  FusedFlashDecodeSdpaOp op(work_group_size, head_groups, config.splits);
  op.args_.AddInt("cache_size", cache_size);
  if (config.use_wave_simd) {
    op.args_.AddInt("slices", slices);
  }
  op.AddSrcTensor("q", q_desc);
  op.AddSrcTensor("k", k_desc);
  op.AddSrcTensor("v", v_desc);

  const bool has_mask = (mask_desc != nullptr);
  const bool is_bool_mask =
      has_mask && mask_desc->GetDataType() == ::ml_drift::DataType::kBool;
  if (has_mask) {
    if (config.use_wave_simd) {
      op.args_.AddInt("is_bool_mask", is_bool_mask ? 1 : 0);
    }
    op.AddSrcTensor("mask", *mask_desc);
  }

  const bool has_param =
      (param_desc != nullptr && attr.runtime_check.src_end_ch_index.has_value());
  if (has_param) {
    op.args_.AddInt("src_end_ch_index", *attr.runtime_check.src_end_ch_index);
    op.AddSrcTensor("params", *param_desc);
  }

  const bool has_softcap = (attr.softcap.has_value() && *attr.softcap > 0.0f);
  if (has_softcap) {
    op.args_.AddFloat("softcap", *attr.softcap);
  }

  op.AddDstTensor("dst", dst_desc);

  const int mask_width = has_mask ? mask_desc->GetBHWCShape().w : 1;
  // See `GenerateImplicitCausalBoundCode` for how a single-token decode query
  // range-checks `param[0]` instead of clamping to it.
  const bool is_single_query = q_desc.GetBHWCShape().w == 1;
  if (config.use_wave_simd) {
    op.code_ = GenerateWaveSimdFlashDecodeCode(
        config.tuning.num_simd_groups, config.heads, config.splits, slices,
        group_size, k_stride_head, k_stride_slice, v_stride_head,
        v_stride_block, has_mask, is_bool_mask, mask_width, has_param,
        attr.is_causal, is_single_query, has_softcap, is_flattened_dst);
  } else if (config.tuning.simd_work_group) {
    op.code_ = GenerateSimdWorkGroupFlashDecodeCode(
        config, slices, group_size, k_stride_head, k_stride_slice,
        v_stride_head, v_stride_block, has_mask, is_bool_mask, mask_width,
        has_param, attr.is_causal, is_single_query, has_softcap,
        is_flattened_dst);
  } else {
    op.code_ = GenerateWorkGroupFlashDecodeCode(
        gpu_info, config, slices, group_size, cache_size, k_stride_head,
        k_stride_slice, v_stride_head, v_stride_block, has_mask, is_bool_mask,
        mask_width, has_param, attr.is_causal, is_single_query, has_softcap,
        is_flattened_dst);
  }
  ResolveWaveSimd(gpu_info, &op.code_);
  // 2 * B * N_q * T * S * H FLOPs each for QK^T and PV, plus ~4 FLOPs per
  // score for online softmax (upper-bounded by cache_size).
  const ::ml_drift::BHWC q_shape = q_desc.GetBHWCShape();
  op.flops_ = static_cast<uint64_t>(q_shape.b) * q_shape.h * q_shape.w *
              cache_size * (4ULL * q_shape.c + 4);
  return std::make_unique<FusedFlashDecodeSdpaOp>(std::move(op));
}

// Combines the partial results that `CreateFusedFlashDecodeSdpa` writes
// with more than one split into the normalized attention output.
std::unique_ptr<::ml_drift::GPUOperation> CreateFusedFlashDecodeCombine(
    const ::ml_drift::TensorDescriptor& part_desc,
    const ::ml_drift::TensorDescriptor& dst_desc, int slices, int q_heads,
    int splits, bool is_flattened_dst) {
  const int wg_size = std::min(slices, 32);
  FusedFlashDecodeCombineOp op(slices, q_heads, splits);
  op.work_group_size_ = ::ml_drift::int3(wg_size, 1, 1);
  op.AddSrcTensor("part", part_desc);
  op.AddDstTensor("dst", dst_desc);
  const std::string ml_read =
      absl::StrCat("ucl::Convert<float4>(args.part.Read(X * ", splits,
                   " + i, head, ", slices, "))");
  op.code_ = absl::StrCat(
      R"(
MAIN_FUNCTION($0) {
  int tid = ucl::GetLocalId<0>();
  int slice = ucl::GetGlobalId<0>();
  int head = ucl::GetGlobalId<1>();
  int X = ucl::GetGlobalId<2>();
  __local float ml_m[)",
      splits, R"(];
  __local float ml_l[)",
      splits, R"(];
  if (head < )",
      q_heads, R"() {
    for (int i = tid; i < )",
      splits, "; i += ", wg_size, R"() {
      float4 ml = )",
      ml_read, R"(;
      ml_m[i] = ml.x;
      ml_l[i] = ml.y;
    }
  }
  ucl::SyncThreads<WorkGroup, Local>();
  if (slice >= )",
      slices, " || head >= ", q_heads, R"() {
    return;
  }
  float m_max = -1.0e30f;
  for (int i = 0; i < )",
      splits, R"(; ++i) {
    if (ml_l[i] > 0.0f) {
      m_max = max(m_max, ml_m[i]);
    }
  }
  float l_sum = 0.0f;
  float4 acc = ucl::Init<float4>(0.0f);
  for (int i = 0; i < )",
      splits, R"(; ++i) {
    float li = ml_l[i];
    if (li > 0.0f) {
      float w = exp(ml_m[i] - m_max);
      l_sum += w * li;
      acc += w * ucl::Convert<float4>(args.part.Read(X * )",
      splits, R"( + i, head, slice));
    }
  }
  float inv_l = l_sum > 0.0f ? 1.0f / l_sum : 0.0f;
  float4 res = acc * inv_l;
  args.dst::type res_value = ucl::Convert<args.dst::type>(res);
)",
      is_flattened_dst
          ? absl::StrCat("  args.dst.Write(res_value, X, 0, head * ", slices,
                         " + slice);\n")
          : "  args.dst.Write(res_value, X, head, slice);\n",
      "}\n");
  return std::make_unique<FusedFlashDecodeCombineOp>(std::move(op));
}

// Prefill tiling: Each threadgroup runs 4 SIMD groups (128 threads)
// and owns BQ=32 query rows
// (4 warps x 8 rows/warp) across GQA sibling query heads sharing the same KV
// head, stepping by BK=16 keys per iteration.
// Threadgroup memory is Q_smem (32x132 halfs = 8,448 B) + KV_smem (2,560 halfs
// = 5,120 B) = 13,568 B (< 16 KB), allowing 2 full threadgroups (8 warps = 256
// threads) per Apple GPU core while keeping live registers <= 48 per thread
// (zero register spills).
constexpr int kPrefillThreadsPerTg = 128;
constexpr int kPrefillTotalRows = 32;
constexpr int kPrefillKeyBlock = 16;

class FusedFlashAttentionPrefillOp : public ::ml_drift::GPUOperation {
 public:
  FusedFlashAttentionPrefillOp() = default;
  FusedFlashAttentionPrefillOp(int q_per_head, int heads_per_tg,
                               int threads_per_tg = kPrefillThreadsPerTg)
      : q_per_head_(q_per_head),
        heads_per_tg_(heads_per_tg),
        threads_per_tg_(threads_per_tg) {}

  ::ml_drift::int3 GetGridSize() const override {
    const int num_q_tiles = (dst_[0]->Width() + q_per_head_ - 1) / q_per_head_;
    const int num_head_groups =
        (dst_[0]->Height() + heads_per_tg_ - 1) / heads_per_tg_;
    return ::ml_drift::int3(num_q_tiles, num_head_groups * threads_per_tg_, 1);
  }

  std::vector<::ml_drift::int3> GetPossibleKernelWorkGroups(
      ::ml_drift::TuningType tuning_type, const ::ml_drift::GpuInfo& gpu_info,
      const ::ml_drift::KernelInfo& kernel_info) const override {
    // The kernel code is generated for this exact work group size, so it
    // cannot shrink. Report no dispatch, which fails tuning with an error,
    // rather than launch a work group the compiled pipeline would reject.
    if (kernel_info.max_work_group_size > 0 &&
        threads_per_tg_ > kernel_info.max_work_group_size) {
      return {};
    }
    return {::ml_drift::int3(1, threads_per_tg_, 1)};
  }

  FusedFlashAttentionPrefillOp(FusedFlashAttentionPrefillOp&&) = default;
  FusedFlashAttentionPrefillOp& operator=(FusedFlashAttentionPrefillOp&&) =
      default;
  FusedFlashAttentionPrefillOp(const FusedFlashAttentionPrefillOp&) = delete;
  FusedFlashAttentionPrefillOp& operator=(const FusedFlashAttentionPrefillOp&) =
      delete;

 private:
  int q_per_head_ = kPrefillTotalRows;
  int heads_per_tg_ = 1;
  int threads_per_tg_ = kPrefillThreadsPerTg;
};

struct FlashPrefillSetup {
  std::unique_ptr<FusedFlashAttentionPrefillOp> op;
  int slices;
  int k_stride_head;
  int k_stride_slice;
  int v_stride_head;
  int gqa_ratio;
  int heads_per_tg;
  int q_per_head;
  bool has_mask;
  int mask_width = 1;
  bool has_param;
  bool has_softcap;
  int threads_per_tg = kPrefillThreadsPerTg;
};

FlashPrefillSetup InitFlashPrefillOp(
    const ::ml_drift::TensorDescriptor& q_desc,
    const ::ml_drift::TensorDescriptor& k_desc,
    const ::ml_drift::TensorDescriptor& v_desc,
    const ::ml_drift::TensorDescriptor* mask_desc,
    const ::ml_drift::TensorDescriptor* param_desc,
    const ::ml_drift::TensorDescriptor& dst_desc,
    const SdpaTransposedAttributes& attr, int total_rows_per_tg,
    int mpp_rows_per_simd_group = 0, int compute_units = 0,
    int max_threads_per_tg = 0) {
  FlashPrefillSetup s;
  const ::ml_drift::BHWC q_shape = q_desc.GetBHWCShape();
  const int cache_size = k_desc.GetBHWCShape().w;
  s.slices = dst_desc.GetBHWCShape().c / 4;
  const int k_o_slices = (cache_size + 3) / 4;
  s.k_stride_slice = k_o_slices * 4;
  s.k_stride_head = s.slices * s.k_stride_slice;
  s.v_stride_head = k_o_slices * s.slices * 4;
  const int q_heads = q_shape.h;
  const int kv_heads = k_desc.GetBHWCShape().h;
  s.gqa_ratio =
      (kv_heads > 0 && q_heads >= kv_heads && (q_heads % kv_heads == 0))
          ? (q_heads / kv_heads)
          : 1;
  const bool metal4_mpp = mpp_rows_per_simd_group > 0;
  if (metal4_mpp) {
    s.heads_per_tg = Metal4MppFlashPrefillHeadsPerThreadgroup(
        s.gqa_ratio, dst_desc.GetBHWCShape().c, /*query_rows=*/q_shape.w,
        q_heads, compute_units, max_threads_per_tg);
  } else {
    s.heads_per_tg =
        (s.gqa_ratio % 4 == 0) ? 4 : ((s.gqa_ratio % 2 == 0) ? 2 : 1);
  }
  s.q_per_head = total_rows_per_tg / s.heads_per_tg;
  if (metal4_mpp && s.heads_per_tg >= 4) {
    // One SIMD group (32 threads) per `mpp_rows_per_simd_group` query rows of
    // each head.
    s.q_per_head = mpp_rows_per_simd_group;
    s.threads_per_tg =
        s.heads_per_tg * kMetal4MppFlashPrefillThreadsPerSimdGroup;
  }

  s.op = std::make_unique<FusedFlashAttentionPrefillOp>(
      s.q_per_head, s.heads_per_tg, s.threads_per_tg);
  s.op->work_group_size_ = ::ml_drift::int3(1, s.threads_per_tg, 1);
  s.op->args_.AddInt("cache_size", cache_size);
  s.op->args_.AddInt("slices", s.slices);
  s.op->AddSrcTensor("q", q_desc);
  s.op->AddSrcTensor("k", k_desc);
  s.op->AddSrcTensor("v", v_desc);

  s.has_mask = (mask_desc != nullptr);
  if (s.has_mask) {
    s.mask_width = mask_desc->GetBHWCShape().w;
    const bool is_bool_mask =
        (mask_desc->GetDataType() == ::ml_drift::DataType::kBool);
    s.op->args_.AddInt("is_bool_mask", is_bool_mask ? 1 : 0);
    s.op->AddSrcTensor("mask", *mask_desc);
  }
  s.has_param = (param_desc != nullptr &&
                 attr.runtime_check.src_end_ch_index.has_value());
  if (s.has_param) {
    s.op->args_.AddInt("src_end_ch_index",
                       *attr.runtime_check.src_end_ch_index);
    s.op->AddSrcTensor("params", *param_desc);
  }
  s.has_softcap = (attr.softcap.has_value() && *attr.softcap > 0.0f);
  if (s.has_softcap) {
    s.op->args_.AddFloat("softcap", *attr.softcap);
  }
  s.op->AddDstTensor("dst", dst_desc);
  // 2 * B * N_q * T * S * H FLOPs each for QK^T and PV, plus ~4 FLOPs per
  // score for online softmax (upper-bounded by cache_size).
  s.op->flops_ = static_cast<uint64_t>(q_shape.b) * q_shape.h * q_shape.w *
                 cache_size * (4ULL * q_shape.c + 4);
  return s;
}

// Emits the shared MAIN_FUNCTION prologue for Metal Flash-Attention prefill:
// tile coordinates, active_tokens/q_start param decode, padded-tile zero-fill
// early exit, and causal/non-causal max_tokens bound.
void AppendFlashPrefillPrologue(const FlashPrefillSetup& s, bool is_causal,
                                int rows_per_warp, std::string* op_code) {
  absl::StrAppend(op_code, R"(
MAIN_FUNCTION($0) {
  int tile_x = ucl::GetGlobalId<0>();
  int tg_y = ucl::GetGroupId<1>();
  int tid = ucl::GetLocalId<1>();
  int sg_id = tid >> 5;
  int lane_id = tid & 31;

  int Y0 = tg_y * )",
                  s.heads_per_tg, R"(;
  int X0 = tile_x * )",
                  s.q_per_head, R"(;
  int Y_warp = Y0 + (sg_id % )",
                  s.heads_per_tg, R"();
  int X_warp = X0 + (sg_id / )",
                  s.heads_per_tg, ") * ", rows_per_warp, R"(;

  int dst_w = args.dst.Width();
  int dst_h = args.dst.Height();
  if (X0 >= dst_w || Y0 >= dst_h) {
    return;
  }

  int active_tokens = args.cache_size;
  int q_start = 0;
)");
  if (s.has_param) {
    absl::StrAppend(op_code, R"(
  int param_slice = args.src_end_ch_index / 4;
  int param_comp = args.src_end_ch_index % 4;
  float4 p_vec = ucl::Convert<float4>(args.params.Read(0, 0, param_slice, 0));
  float p_raw = (param_comp == 0) ? p_vec.x : ((param_comp == 1) ? p_vec.y : ((param_comp == 2) ? p_vec.z : p_vec.w));
  int param_val = (int)p_raw;
  if (param_val > 0 && param_val <= args.cache_size) {
    active_tokens = param_val;
  }
  float4 p_start_vec = ucl::Convert<float4>(args.params.Read(0, 0, 0, 0));
  int start_val = (int)p_start_vec.x;
  if (start_val > 0 && start_val < active_tokens) {
    q_start = start_val;
  }
)");
  }
  absl::StrAppend(op_code, R"(
  int valid_w = min(dst_w, active_tokens - q_start);
  if (X0 >= valid_w) {
    if (lane_id < args.slices && Y_warp < dst_h) {
      args.dst::type zero_value = ucl::Convert<args.dst::type>(float4(0.0f));
      for (int r = 0; r < )",
                  rows_per_warp, R"(; ++r) {
        if (X_warp + r < dst_w) {
          args.dst.Write(zero_value, X_warp + r, Y_warp, lane_id);
        }
      }
    }
    return;
  }
)");
  if (is_causal) {
    absl::StrAppend(op_code, "\n  int max_tokens = min(X0 + ", s.q_per_head,
                    " + q_start, active_tokens);\n");
  } else {
    absl::StrAppend(op_code, "\n  int max_tokens = active_tokens;\n");
  }
}

std::unique_ptr<::ml_drift::GPUOperation> CreateFusedFlashAttentionPrefill(
    const ::ml_drift::GpuInfo& gpu_info,
    const ::ml_drift::TensorDescriptor& q_desc,
    const ::ml_drift::TensorDescriptor& k_desc,
    const ::ml_drift::TensorDescriptor& v_desc,
    const ::ml_drift::TensorDescriptor* mask_desc,
    const ::ml_drift::TensorDescriptor* param_desc,
    const ::ml_drift::TensorDescriptor& dst_desc,
    const SdpaTransposedAttributes& attr) {
  FlashPrefillSetup s =
      InitFlashPrefillOp(q_desc, k_desc, v_desc, mask_desc, param_desc,
                         dst_desc, attr, kPrefillTotalRows);
  const int slices = s.slices;
  const int v_stride_s = slices * 4;
  const int k_stride_head = s.k_stride_head;
  const int k_stride_slice = s.k_stride_slice;
  const int v_stride_head = s.v_stride_head;
  const int gqa_ratio = s.gqa_ratio;
  const bool has_mask = s.has_mask;
  const bool has_softcap = s.has_softcap;

  const int td = (slices + 1) / 2;  // 8-channel MMA tiles along head_dim
  const int bd_padded = td * 8;
  const int ldq = bd_padded + 4;    // 132 halfs (8,448 B for 32 rows)
  const int ldk = 20;               // 16 keys + 4 padding halfs
  const int ldv = bd_padded + 4;    // 132 halfs
  const int q_smem_size = kPrefillTotalRows * ldq;
  const int kv_smem_size = std::max(bd_padded * ldk, kPrefillKeyBlock * ldv);
  const int k_load_iters = (slices + 7) / 8;

  std::string op_code;
  absl::StrAppend(&op_code, R"(
#pragma OPENCL EXTENSION ucl_wave_simd: enable
#include <metal_simdgroup_matrix>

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
)");
  const bool is_causal = attr.is_causal;
  AppendFlashPrefillPrologue(s, is_causal, /*rows_per_warp=*/8, &op_code);
  absl::StrAppend(&op_code, R"(  float inv_ln2 = 1.4426950408889634f;

  // Local memory: 8,448 B (Q_smem) + 5,120 B (KV_smem) = 13,568 B.
  __local half Q_smem[)",
                  q_smem_size, R"(];
  __local half KV_smem[)",
                  kv_smem_size, R"(];
  __local half* K_smem = KV_smem;
  __local half* V_smem = KV_smem;

  // Stage scaled Q into Q_smem[sg_id * 8 + r][lane_id * 4].
  for (int r = 0; r < 8; ++r) {
    int q_x = X_warp + r;
    int q_row_off = (sg_id * 8 + r) * )",
                  ldq, R"(;
    if (lane_id < )",
                  slices, R"() {
      bool q_ok = (q_x < valid_w && Y_warp < dst_h);
      half4 q_v = q_ok ? ucl::Convert<half4>(
                             ucl::Convert<float4>(
                                 args.q.Read(q_x, Y_warp, lane_id)) *
                             inv_ln2)
                       : half4(0.0h);
      *reinterpret_cast<__local half4*>(
          &Q_smem[q_row_off + lane_id * 4]) = q_v;
    }
)");
  if (bd_padded > slices * 4) {
    absl::StrAppend(&op_code, "    if (lane_id == 0) {\n");
    for (int c = slices * 4; c < bd_padded; ++c) {
      absl::StrAppend(&op_code, "      Q_smem[q_row_off + ", c, "] = 0.0h;\n");
    }
    absl::StrAppend(&op_code, "    }\n");
  }
  absl::StrAppend(&op_code, R"(  }

  // Apple simdgroup_matrix<T, 8, 8> lane-to-(row, col) fragment mapping.
  int qid = lane_id >> 2;
  int sm = (qid & 4) + ((lane_id >> 1) & 3);
  int sn = ((qid & 2) << 1) + ((lane_id & 1) << 1);
  int q_smem_base = (sg_id * 8 + sm) * )",
                  ldq, R"( + sn;

  int X_row = X_warp + sm;
  int P_row = X_row + q_start;
  bool row_valid = (X_row < valid_w && Y_warp < dst_h);

  float m_prev = -10000.0f;
  float l_prev = 0.0f;
)");
  for (int id = 0; id < td; ++id) {
    absl::StrAppend(&op_code, "  float2 o_frag", id, " = float2(0.0f);\n");
  }

  // KV buffer base addressing (Grouped-Query Attention).
  // K layout (WeightsLayout::kOSpatialIOGroupO4I4):
  //   [kv_heads, slices, k_o_slices, 4_keys, 4_channels] where each half4
  //   holds 4 channels (4*c_slice..4*c_slice+3) for one key at linear index
  //   k_head_base + c_slice * k_stride_slice + key_idx.
  // V layout (WeightsLayout::kOSpatialIOGroupI4O4):
  //   [kv_heads, k_o_slices, 4_keys, slices, 4_channels] where each half4
  //   holds 4 channels (4*c_slice..4*c_slice+3) for key (g*4 + t) at linear
  //   index v_head_base + (g*4 + v_k_sub) * slices + v_c_slice.
  absl::StrAppend(&op_code, "\n  int kv_head = ",
                  (gqa_ratio > 1 ? absl::StrCat("Y0 / ", gqa_ratio) : "Y0"),
                  ";\n  int k_head_base = kv_head * ", k_stride_head,
                  ";\n  int v_head_base = kv_head * ", v_stride_head,
                  ";\n  int k_s = tid & 15;\n  int k_cg = tid >> 4;\n"
                  "  int v_k_sub = tid & 3;\n  int v_c_slice = tid >> 2;\n"
                  "  int v_c_col = v_c_slice * 4;\n\n");

  auto emit_key_block_body = [&](bool is_interior) {
    absl::StrAppend(&op_code, "    ucl::SyncThreads<WorkGroup, Local>();\n");
    // 1. Coalesced K load (16 contiguous half4 keys across k_s = tid & 15,
    // 8 slices per iteration across k_cg = tid >> 4).
    if (is_interior && (slices % 8 == 0)) {
      absl::StrAppend(
          &op_code, "    #pragma unroll\n    for (int r = 0; r < ",
          k_load_iters, "; ++r) {\n      int c_sl = r * 8 + k_cg;\n",
          "      half4 kv = ucl::Convert<half4>(args.k.Read(k_head_base + "
          "c_sl * ",
          k_stride_slice, " + key_base + k_s));\n",
          "      int k_r = c_sl * 4;\n", "      K_smem[(k_r + 0) * ", ldk,
          " + k_s] = kv.x;\n", "      K_smem[(k_r + 1) * ", ldk,
          " + k_s] = kv.y;\n", "      K_smem[(k_r + 2) * ", ldk,
          " + k_s] = kv.z;\n", "      K_smem[(k_r + 3) * ", ldk,
          " + k_s] = kv.w;\n    }\n");
    } else {
      absl::StrAppend(
          &op_code, "    #pragma unroll\n    for (int r = 0; r < ",
          k_load_iters, "; ++r) {\n      int c_sl = r * 8 + k_cg;\n",
          "      bool k_ok = (c_sl < ", slices,
          " && (key_base + k_s) < active_tokens);\n",
          "      half4 kv = k_ok ? "
          "ucl::Convert<half4>(args.k.Read(k_head_base + c_sl * ",
          k_stride_slice, " + key_base + k_s)) : half4(0.0h);\n",
          "      if (c_sl < ", slices, ") {\n",
          "        int k_r = c_sl * 4;\n", "        K_smem[(k_r + 0) * ", ldk,
          " + k_s] = kv.x;\n", "        K_smem[(k_r + 1) * ", ldk,
          " + k_s] = kv.y;\n", "        K_smem[(k_r + 2) * ", ldk,
          " + k_s] = kv.z;\n", "        K_smem[(k_r + 3) * ", ldk,
          " + k_s] = kv.w;\n      }\n    }\n");
    }
    if (bd_padded > slices * 4) {
      absl::StrAppend(&op_code, "    if (tid < 16) {\n");
      for (int c = slices * 4; c < bd_padded; ++c) {
        absl::StrAppend(&op_code, "      K_smem[", c * ldk,
                        " + tid] = 0.0h;\n");
      }
      absl::StrAppend(&op_code, "    }\n");
    }
    absl::StrAppend(
        &op_code, "    ucl::SyncThreads<WorkGroup, Local>();\n\n",
        "    // 2. Hardware FP16->FP32 simdgroup_matrix Q * K^T (8x16 per "
        "warp).\n",
        "    float2 s_frag0 = float2(0.0f);\n",
        "    float2 s_frag1 = float2(0.0f);\n",
        "    #pragma unroll\n    for (int dd = 0; dd < ", td, "; ++dd) {\n",
        "      half2 qf = *reinterpret_cast<const __local "
        "half2*>(&Q_smem[q_smem_base + dd * 8]);\n",
        "      int k_off = (dd * 8 + sm) * ", ldk, " + sn;\n",
        "      half2 kf0 = *reinterpret_cast<const __local "
        "half2*>(&K_smem[k_off + 0]);\n",
        "      half2 kf1 = *reinterpret_cast<const __local "
        "half2*>(&K_smem[k_off + 8]);\n",
        "      s_frag0 = mma_f16_f32_8x8(qf, kf0, s_frag0);\n",
        "      s_frag1 = mma_f16_f32_8x8(qf, kf1, s_frag1);\n    }\n");

    // 3. Optional softcapping, mask, and active/causal key bounds.
    if (has_softcap) {
      for (int ik = 0; ik < 2; ++ik) {
        absl::StrAppend(
            &op_code, "    s_frag", ik,
            ".x = (float)args.softcap * tanh((s_frag", ik,
            ".x / inv_ln2) / (float)args.softcap) * inv_ln2;\n", "    s_frag",
            ik, ".y = (float)args.softcap * tanh((s_frag", ik,
            ".y / inv_ln2) / (float)args.softcap) * inv_ln2;\n");
      }
    }

    if (!is_interior) {
      for (int ik = 0; ik < 2; ++ik) {
        absl::StrAppend(&op_code, "    int col", ik, "_0 = key_base + ", ik * 8,
                        " + sn;\n", "    int col", ik, "_1 = col", ik,
                        "_0 + 1;\n");
        if (has_mask) {
          const char* mask_row = (s.mask_width == 1) ? "0" : "X_row";
          for (int c = 0; c < 2; ++c) {
            absl::StrAppend(
                &op_code, "    bool m_ok", ik, "_", c, " = (row_valid && col",
                ik, "_", c, " < active_tokens);\n", "    int msl", ik, "_", c,
                " = col", ik, "_", c, " >> 2;\n", "    int mcm", ik, "_", c,
                " = col", ik, "_", c, " & 3;\n", "    half4 mk", ik, "_", c,
                " = m_ok", ik, "_", c, " ? ucl::Convert<half4>(args.mask.Read(",
                mask_row, ", 0, msl", ik, "_", c, ")) : half4(0.0h);\n",
                "    float mv", ik, "_", c, " = (float)((mcm", ik, "_", c,
                " == 0) ? mk", ik, "_", c, ".x : ((mcm", ik, "_", c,
                " == 1) ? mk", ik, "_", c, ".y : ((mcm", ik, "_", c,
                " == 2) ? mk", ik, "_", c, ".z : mk", ik, "_", c, ".w)));\n",
                "    if (args.is_bool_mask) {\n", "      if (mv", ik, "_", c,
                " < 0.5f) s_frag", ik, (c == 0 ? ".x" : ".y"),
                " = -10000.0f;\n", "    } else {\n", "      s_frag", ik,
                (c == 0 ? ".x" : ".y"), " += mv", ik, "_", c, " * inv_ln2;\n",
                "    }\n");
          }
        }
        if (is_causal) {
          absl::StrAppend(&op_code, "    if (col", ik,
                          "_0 >= active_tokens || col", ik,
                          "_0 > P_row) s_frag", ik, ".x = -10000.0f;\n",
                          "    if (col", ik, "_1 >= active_tokens || col", ik,
                          "_1 > P_row) s_frag", ik, ".y = -10000.0f;\n");
        } else {
          absl::StrAppend(&op_code, "    if (col", ik,
                          "_0 >= active_tokens) s_frag", ik,
                          ".x = -10000.0f;\n", "    if (col", ik,
                          "_1 >= active_tokens) s_frag", ik,
                          ".y = -10000.0f;\n");
        }
      }
    }

    // 4. Online softmax reduction across the 4 threads sharing row `sm`
    // (lanes XOR 1 and XOR 8 in Apple's 8x8 simdgroup_matrix layout).
    absl::StrAppend(&op_code, R"(
    float row_max = max(max(s_frag0.x, s_frag0.y), max(s_frag1.x, s_frag1.y));
    row_max = max(row_max, ucl::WaveShuffleXor(row_max, 1u));
    row_max = max(row_max, ucl::WaveShuffleXor(row_max, 8u));
    float m_new = max(m_prev, row_max);
    float alp = exp2(m_prev - m_new);

    float2 p0_f = exp2(s_frag0 - m_new);
    float2 p1_f = exp2(s_frag1 - m_new);

    float row_sum = (p0_f.x + p0_f.y) + (p1_f.x + p1_f.y);
    row_sum += ucl::WaveShuffleXor(row_sum, 1u);
    row_sum += ucl::WaveShuffleXor(row_sum, 8u);
    l_prev = fma(l_prev, alp, row_sum);
    m_prev = m_new;

    half2 p_frag0 = half2(p0_f);
    half2 p_frag1 = half2(p1_f);
)");
    for (int id = 0; id < td; ++id) {
      absl::StrAppend(&op_code, "    o_frag", id, " *= alp;\n");
    }

    // 5. Coalesced half4 V load into V_smem[16][ldv] (placed after softmax so
    // s_frag0..1 are already dead, keeping register pressure low).
    absl::StrAppend(&op_code, "\n    ucl::SyncThreads<WorkGroup, Local>();\n");
    if (is_interior) {
      if (slices == 32) {
        absl::StrAppend(
            &op_code,
            "    {\n      int v_idx = v_head_base + (key_base / 4) * ",
            v_stride_s,
            " + tid;\n"
            "      #pragma unroll\n      for (int g = 0; g < 4; ++g) {\n"
            "        half4 vv = ucl::Convert<half4>(args.v.Read(v_idx + g * ",
            v_stride_s,
            "));\n"
            "        *reinterpret_cast<__local half4*>(&V_smem[(g * 4 + "
            "v_k_sub) * ",
            ldv, " + v_c_col]) = vv;\n      }\n    }\n");
      } else {
        absl::StrAppend(
            &op_code, "    if (v_c_slice < ", slices, ") {\n",
            "      int v_idx = v_head_base + (key_base / 4) * ", v_stride_s,
            " + tid;\n"
            "      #pragma unroll\n      for (int g = 0; g < 4; ++g) {\n"
            "        half4 vv = ucl::Convert<half4>(args.v.Read(v_idx + g * ",
            v_stride_s,
            "));\n"
            "        *reinterpret_cast<__local half4*>(&V_smem[(g * 4 + "
            "v_k_sub) * ",
            ldv, " + v_c_col]) = vv;\n      }\n    }\n");
      }
    } else {
      absl::StrAppend(
          &op_code, "    if (v_c_slice < ", slices, ") {\n",
          "      #pragma unroll\n      for (int g = 0; g < 4; ++g) {\n",
          "        int gk = key_base + g * 4 + v_k_sub;\n",
          "        half4 vv = (gk < active_tokens) ? "
          "ucl::Convert<half4>(args.v.Read(v_head_base + (key_base / 4 + g) * ",
          v_stride_s, " + tid)) : half4(0.0h);\n",
          "        *reinterpret_cast<__local half4*>(&V_smem[(g * 4 + "
          "v_k_sub) * ",
          ldv, " + v_c_col]) = vv;\n      }\n    }\n");
    }
    if (bd_padded > slices * 4) {
      absl::StrAppend(&op_code, "    if (tid < 16) {\n");
      for (int c = slices * 4; c < bd_padded; ++c) {
        absl::StrAppend(&op_code, "      V_smem[tid * ", ldv, " + ", c,
                        "] = 0.0h;\n");
      }
      absl::StrAppend(&op_code, "    }\n");
    }

    // 6. Wait for V_smem and compute P * V (8x128 per warp).
    absl::StrAppend(&op_code, "    ucl::SyncThreads<WorkGroup, Local>();\n");
    for (int id = 0; id < td; ++id) {
      absl::StrAppend(
          &op_code, "    {\n      int v_col = ", id * 8, " + sn;\n",
          "      half2 vf0 = *reinterpret_cast<const __local "
          "half2*>(&V_smem[(0 + sm) * ",
          ldv, " + v_col]);\n", "      o_frag", id,
          " = mma_f16_f32_8x8(p_frag0, vf0, o_frag", id, ");\n",
          "      half2 vf1 = *reinterpret_cast<const __local "
          "half2*>(&V_smem[(8 + sm) * ",
          ldv, " + v_col]);\n", "      o_frag", id,
          " = mma_f16_f32_8x8(p_frag1, vf1, o_frag", id, ");\n", "    }\n");
    }
  };

  // 6. Main key loop: fast interior loop (when no external mask) + boundary
  // tail.
  absl::StrAppend(&op_code, "  int key_base = 0;\n");
  if (!has_mask) {
    if (is_causal) {
      absl::StrAppend(&op_code,
                      "  int interior_end = min(X0 + q_start + 1, max_tokens)"
                      " - ",
                      kPrefillKeyBlock, ";\n");
    } else {
      absl::StrAppend(&op_code, "  int interior_end = max_tokens - ",
                      kPrefillKeyBlock, ";\n");
    }
    absl::StrAppend(&op_code,
                    "  for (; key_base <= interior_end; key_base += ",
                    kPrefillKeyBlock, ") {\n");
    emit_key_block_body(/*is_interior=*/true);
    absl::StrAppend(&op_code, "  }\n");
  }
  absl::StrAppend(&op_code, "  for (; key_base < max_tokens; key_base += ",
                  kPrefillKeyBlock, ") {\n");
  emit_key_block_body(/*is_interior=*/false);
  absl::StrAppend(&op_code, "  }\n\n");

  // 7. Normalize output and write float4 slices via Q_smem (reusing Q_smem so
  // KV_smem stays at 5,120 B).
  absl::StrAppend(&op_code, R"(  float inv_l = 1.0f / (l_prev + 1e-10f);
  ucl::SyncThreads<WorkGroup, Local>();
  __local half* warp_smem = &Q_smem[sg_id * 8 * )",
                  ldq, "];\n");
  for (int id = 0; id < td; ++id) {
    absl::StrAppend(&op_code,
                    "  *reinterpret_cast<__local half2*>(&warp_smem[sm * ",
                    ldq, " + ", id * 8, " + sn]) = half2(o_frag", id,
                    " * inv_l);\n");
  }
  absl::StrAppend(&op_code, R"(  ucl::SyncThreads<SubGroup, Local>();
  if (lane_id < args.slices && Y_warp < dst_h) {
    for (int r = 0; r < 8; ++r) {
      int out_x = X_warp + r;
      if (out_x < valid_w) {
        half4 out_v = *reinterpret_cast<const __local half4*>(
            &warp_smem[r * )",
                  ldq, R"( + lane_id * 4]);
        args.dst::type res_value = ucl::Convert<args.dst::type>(out_v);
        args.dst.Write(res_value, out_x, Y_warp, lane_id);
      } else if (out_x < dst_w) {
        args.dst::type zero_value =
            ucl::Convert<args.dst::type>(float4(0.0f));
        args.dst.Write(zero_value, out_x, Y_warp, lane_id);
      }
    }
  }
}
)");

  ResolveWaveSimd(gpu_info, &op_code);
  s.op->code_ = std::move(op_code);
  return std::move(s.op);
}

// Apple10+ Metal 4.0 MPP (`mpp::tensor_ops::matmul2d`, `execution_simdgroup`)
// Flash-Attention prefill kernel for head_dim 64 and 128.
//
// Each SIMD group owns 16 query rows of one query head and the work group
// processes `Metal4MppFlashPrefillHeadsPerThreadgroup` GQA sibling heads that
// share each K/V tile load: 4 to 16 heads give 128 to 512 threads with 16 rows
// per head; 1 or 2 heads give 128 threads with BQ=64 rows in total. Each work
// group steps through BK=32 keys:
// - Q stays in register cooperative tensors (zero Q smem).
// - K and V use separate coalesced half4 threadgroup tiles (8/16 KB) with 2
//   barriers per 32 keys (4x fewer barriers than the 8x8 simdgroup_matrix op).
// - Online softmax packs directly into the 16x32 FP16 P cooperative tensor.
constexpr int kMppPrefillTotalRows = 64;
constexpr int kMppPrefillRowsPerSimdGroup =
    kMetal4MppFlashPrefillRowsPerSimdGroup;
constexpr int kMppPrefillKeyBlock = 32;
// Threads of each block that loads a V tile (`v_sub` indexes the blocks). The
// generated code masks the thread index with `tid & 127` accordingly.
constexpr int kMppPrefillVLoadThreads = 128;

// Emits one BK=32 key-block iteration of the Metal 4 MPP Flash-Attention
// prefill kernel: coalesced K/V threadgroup loads, MPP Q*K^T, optional
// softcap/mask/bounds handling (when `!is_interior`), online softmax, and
// MPP P*V accumulation.
void AppendFlashPrefillMppKeyBlock(const FlashPrefillSetup& s, bool is_causal,
                                   bool is_interior, std::string* op_code) {
  const int head_dim = s.slices * 4;
  ABSL_CHECK(head_dim == 64 || head_dim == 128);
  const int num_d_blocks = head_dim / 32;  // 2 for head_dim=64, 4 for 128.
  // V is loaded as `v_groups` passes of `v_key_step` keys by
  // `kMppPrefillVLoadThreads` threads; extra blocks of that many threads
  // (`v_sub`) split the passes between them.
  ABSL_CHECK_EQ(s.threads_per_tg % kMppPrefillVLoadThreads, 0);
  const int num_sg =
      s.threads_per_tg / kMetal4MppFlashPrefillThreadsPerSimdGroup;
  ABSL_CHECK_EQ(s.slices % num_sg, 0);
  const int k_load_iters = s.slices / num_sg;  // 8 for head_dim=128 at 4 SGs.
  const int v_blocks = s.threads_per_tg / kMppPrefillVLoadThreads;
  const int v_groups = ((s.slices == 16) ? 4 : 8) / v_blocks;
  const int v_key_step = kMppPrefillKeyBlock / (v_groups * v_blocks);
  const char* v_k_off = (s.slices == 16) ? "v_blk2 * 4 + v_k_sub" : "v_k_sub";

  // 1. Coalesced K load into K_smem[32][head_dim] (half4 per thread).
  if (!is_interior) {
    absl::StrAppend(
        op_code, "    bool k_in_bounds = (key_base + k_s < active_tokens);\n");
  }
  absl::StrAppend(op_code, "    #pragma unroll\n    for (int r = 0; r < ",
                  k_load_iters, "; ++r) {\n      int c_sl = r * ", num_sg,
                  " + k_cg;\n");
  if (is_interior) {
    absl::StrAppend(op_code, "      K_smem_x4[k_s * ", s.slices,
                    " + c_sl] = ucl::Convert<half4>(args.k.Read("
                    "k_head_base + c_sl * ",
                    s.k_stride_slice, " + key_base + k_s));\n    }\n");
  } else {
    absl::StrAppend(op_code,
                    "      half4 kv = k_in_bounds ? ucl::Convert<half4>("
                    "args.k.Read(k_head_base + c_sl * ",
                    s.k_stride_slice, " + key_base + k_s)) : half4(0.0h);\n"
                    "      K_smem_x4[k_s * ",
                    s.slices, " + c_sl] = kv;\n    }\n");
  }

  // 2. Coalesced V load into V_smem[32][head_dim] (100% active threads).
  absl::StrAppend(
      op_code, "    {\n      int v_idx = v_head_base + (key_base / 4) * ",
      head_dim,
      " + (tid & 127);\n      #pragma unroll\n"
      "      for (int g0 = 0; g0 < ",
      v_groups, "; ++g0) {\n        int g = g0 * ", v_blocks,
      " + v_sub;\n        int lk = g * ", v_key_step, " + ", v_k_off, ";\n");
  if (is_interior) {
    absl::StrAppend(op_code,
                    "        half4 vv = ucl::Convert<half4>("
                    "args.v.Read(v_idx + g * 128));\n");
  } else {
    absl::StrAppend(op_code,
                    "        half4 vv = (key_base + lk < active_tokens) ? "
                    "ucl::Convert<half4>(args.v.Read(v_idx + g * 128))"
                    " : half4(0.0h);\n");
  }
  absl::StrAppend(op_code, "        V_smem_x4[lk * ", s.slices,
                  " + v_c_slice] = vv;\n      }\n    }\n");

  // Barrier 1 + 3. Hardware NAX MPP Q * K^T (16x32 per SIMD group).
  absl::StrAppend(op_code,
                  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                  "    #pragma clang loop unroll(full)\n"
                  "    for (uint16_t i = 0; i < 16; ++i) s_acc[i] = 0.0f;\n");
  for (int d = 0; d < num_d_blocks; ++d) {
    absl::StrAppend(op_code,
                    "    {\n      auto k_tile = tensor(K_smem, dextents<int, "
                    "2>(",
                    head_dim, ", 32)).slice(", d * 32, ", 0);\n      op_qk.run("
                    "q_reg",
                    d, ", k_tile, s_acc);\n    }\n");
  }

  // 4. Optional softcap, mask, and active/causal bounds.
  if (s.has_softcap) {
    absl::StrAppend(
        op_code,
        "    #pragma clang loop unroll(full)\n"
        "    for (uint16_t i = 0; i < 16; ++i) {\n"
        "      s_acc[i] = (float)args.softcap * tanh((s_acc[i] / inv_ln2) / "
        "(float)args.softcap) * inv_ln2;\n    }\n");
  }
  if (!is_interior) {
    constexpr absl::string_view kComps[4] = {"x", "y", "z", "w"};
    for (int nt = 0; nt < 2; ++nt) {
      absl::StrAppend(op_code, "    {\n      int col_base = key_base + ",
                      nt * 16, " + slice_sub_id * 4;\n");
      for (int sub = 0; sub < 2; ++sub) {
        const int base = nt * 8 + sub * 4;
        const char* row_valid = sub == 0 ? "row0_valid" : "row1_valid";
        const char* x_row = sub == 0 ? "X_row0" : "X_row1";
        const char* p_row = sub == 0 ? "P_row0" : "P_row1";
        if (s.has_mask) {
          const char* mask_row = (s.mask_width == 1) ? "0" : x_row;
          absl::StrAppend(
              op_code, "      {\n        float4 mv = (", row_valid,
              " && col_base < active_tokens) ? ucl::Convert<float4>("
              "args.mask.Read(",
              mask_row,
              ", 0, col_base >> 2)) : float4(0.0f);\n"
              "        if (args.is_bool_mask) {\n");
          for (int c = 0; c < 4; ++c) {
            absl::StrAppend(op_code, "          if (mv.", kComps[c],
                            " < 0.5f) s_acc[", base + c, "] = -1.0e20f;\n");
          }
          absl::StrAppend(op_code, "        } else {\n");
          for (int c = 0; c < 4; ++c) {
            absl::StrAppend(op_code, "          s_acc[", base + c,
                            "] += mv.", kComps[c], " * inv_ln2;\n");
          }
          absl::StrAppend(op_code, "        }\n      }\n");
        }
        for (int c = 0; c < 4; ++c) {
          if (is_causal) {
            absl::StrAppend(op_code, "      if (col_base + ", c,
                            " >= active_tokens || col_base + ", c, " > ", p_row,
                            ") s_acc[", base + c, "] = -1.0e20f;\n");
          } else {
            absl::StrAppend(op_code, "      if (col_base + ", c,
                            " >= active_tokens) s_acc[", base + c,
                            "] = -1.0e20f;\n");
          }
        }
      }
      absl::StrAppend(op_code, "    }\n");
    }
  }

  // 5. Online softmax -> p_reg, rescale o_acc, and accumulate P * V via MPP.
  absl::StrAppend(op_code, R"(
    half4 p0_0, p0_1, p1_0, p1_1;
    float alp0 = SoftmaxRow(
        m_prev0, l_prev0, float4(s_acc[0], s_acc[1], s_acc[2], s_acc[3]),
        float4(s_acc[8], s_acc[9], s_acc[10], s_acc[11]), p0_0, p0_1);
    float alp1 = SoftmaxRow(
        m_prev1, l_prev1, float4(s_acc[4], s_acc[5], s_acc[6], s_acc[7]),
        float4(s_acc[12], s_acc[13], s_acc[14], s_acc[15]), p1_0, p1_1);
    RegsToMatrix(p_reg, 0, p0_0, p1_0);
    RegsToMatrix(p_reg, 8, p0_1, p1_1);
)");
  for (int d = 0; d < num_d_blocks; ++d) {
    absl::StrAppend(
        op_code, "    ScaleAcc(o_acc", d,
        ", alp0, alp1);\n"
        "    {\n      auto v_tile = tensor(V_smem, dextents<int, 2>(",
        head_dim, ", 32)).slice(", d * 32,
        ", 0);\n      op_pv.run(p_reg, v_tile, o_acc", d, ");\n    }\n");
  }

  // Barrier 2: protect K_smem/V_smem before next key block overwrites them.
  absl::StrAppend(op_code,
                  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
}

std::unique_ptr<::ml_drift::GPUOperation> CreateFusedFlashAttentionPrefillMpp(
    const ::ml_drift::GpuInfo& gpu_info,
    const ::ml_drift::TensorDescriptor& q_desc,
    const ::ml_drift::TensorDescriptor& k_desc,
    const ::ml_drift::TensorDescriptor& v_desc,
    const ::ml_drift::TensorDescriptor* mask_desc,
    const ::ml_drift::TensorDescriptor* param_desc,
    const ::ml_drift::TensorDescriptor& dst_desc,
    const SdpaTransposedAttributes& attr) {
  FlashPrefillSetup s = InitFlashPrefillOp(
      q_desc, k_desc, v_desc, mask_desc, param_desc, dst_desc, attr,
      kMppPrefillTotalRows, kMppPrefillRowsPerSimdGroup,
      gpu_info.GetComputeUnitsCount(), gpu_info.GetMaxWorkGroupTotalSize());
  const int head_dim = dst_desc.GetBHWCShape().c;
  const int num_d_blocks = head_dim / 32;  // 2 for head_dim=64, 4 for 128.
  const bool is_causal = attr.is_causal;

  std::string op_code;
  absl::StrAppend(&op_code, R"(
#pragma OPENCL EXTENSION ucl_wave_simd: enable
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

template <typename T, typename Vec4>
inline void RegsToMatrix(thread T& mat, int off, Vec4 p0, Vec4 p1) {
  mat[off + 0] = p0.x; mat[off + 1] = p0.y;
  mat[off + 2] = p0.z; mat[off + 3] = p0.w;
  mat[off + 4] = p1.x; mat[off + 5] = p1.y;
  mat[off + 6] = p1.z; mat[off + 7] = p1.w;
}

inline float SoftmaxRow(thread float& m_prev, thread float& l_prev,
                        float4 v0, float4 v1,
                        thread half4& p0, thread half4& p1) {
  float4 mx = max(v0, v1);
  float rmax = max(max(mx.x, mx.y), max(mx.z, mx.w));
  rmax = max(rmax, ucl::WaveShuffleXor(rmax, 1u));
  rmax = max(rmax, ucl::WaveShuffleXor(rmax, 8u));
  float m_new = max(m_prev, rmax);
  float alp = exp2(m_prev - m_new);
  float4 e0 = exp2(v0 - m_new);
  float4 e1 = exp2(v1 - m_new);
  float4 es = e0 + e1;
  float rsum = (es.x + es.y) + (es.z + es.w);
  rsum += ucl::WaveShuffleXor(rsum, 1u);
  rsum += ucl::WaveShuffleXor(rsum, 8u);
  l_prev = fma(l_prev, alp, rsum);
  m_prev = m_new;
  p0 = half4(e0);
  p1 = half4(e1);
  return alp;
}

template <typename T>
inline void ScaleAcc(thread T& acc, float alp0, float alp1) {
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < 4; ++i) {
    acc[i] *= alp0;
    acc[i + 8] *= alp0;
    acc[i + 4] *= alp1;
    acc[i + 12] *= alp1;
  }
}
)");
  AppendFlashPrefillPrologue(s, is_causal, kMppPrefillRowsPerSimdGroup,
                             &op_code);

  // Apple Metal 4 MPP execution_simdgroup cooperative tensor lane mapping:
  // fm in [0..7] is row mod 8; slice_sub_id in [0..3] selects 4 contiguous
  // columns per 16-col tile. Lanes sharing the same row are XOR 1 and XOR 8.
  absl::StrAppend(&op_code, R"(  const float inv_ln2 = 1.4426950408889634f;
  const short quad_id = lane_id >> 2;
  const short fm = ((quad_id & 4) | ((lane_id >> 1) & 3));
  const short slice_sub_id = ((quad_id & 2) | (lane_id & 1));

  const int X_row0 = X_warp + fm;
  const int X_row1 = X_warp + 8 + fm;
  const int P_row0 = X_row0 + q_start;
  const int P_row1 = X_row1 + q_start;
  const bool row0_valid = (X_row0 < valid_w && Y_warp < dst_h);
  const bool row1_valid = (X_row1 < valid_w && Y_warp < dst_h);

  threadgroup half K_smem[)",
                  kMppPrefillKeyBlock * head_dim, R"(];
  threadgroup half4* K_smem_x4 = reinterpret_cast<threadgroup half4*>(K_smem);
  threadgroup half V_smem[)",
                  kMppPrefillKeyBlock * head_dim, R"(];
  threadgroup half4* V_smem_x4 = reinterpret_cast<threadgroup half4*>(V_smem);

  constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 32, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc_qk, metal::execution_simdgroup> op_qk;
  constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 32, false, false, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc_pv, metal::execution_simdgroup> op_pv;
)");
  absl::StrAppend(
      &op_code, "  auto k_tile_probe = tensor(K_smem, dextents<int, 2>(",
      head_dim, ", 32)).slice(0, 0);\n",
      "  auto v_tile_probe = tensor(V_smem, dextents<int, 2>(", head_dim,
      ", 32)).slice(0, 0);\n");

  // Load scaled Q directly into register cooperative tensors (zero Q smem).
  for (int d = 0; d < num_d_blocks; ++d) {
    absl::StrAppend(&op_code, "  auto q_reg", d,
                    " = op_qk.get_left_input_cooperative_tensor"
                    "<half, half, float>();\n");
    for (int h = 0; h < 2; ++h) {
      absl::StrAppend(
          &op_code, "  {\n    int s = ", d * 8 + h * 4, " + slice_sub_id;\n",
          "    half4 q0 = row0_valid ? ucl::Convert<half4>("
          "ucl::Convert<float4>(args.q.Read(X_row0, Y_warp, s)) * inv_ln2)"
          " : half4(0.0h);\n"
          "    half4 q1 = row1_valid ? ucl::Convert<half4>("
          "ucl::Convert<float4>(args.q.Read(X_row1, Y_warp, s)) * inv_ln2)"
          " : half4(0.0h);\n"
          "    RegsToMatrix(q_reg", d, ", ", h * 8, ", q0, q1);\n  }\n");
    }
  }

  absl::StrAppend(&op_code, R"(
  auto p_reg = op_pv.get_left_input_cooperative_tensor<half, half, float>();
  auto s_acc = op_qk.get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(q_reg0)>, decltype(k_tile_probe),
      float>();
)");
  for (int d = 0; d < num_d_blocks; ++d) {
    absl::StrAppend(&op_code, "  auto o_acc", d,
                    " = op_pv.get_destination_cooperative_tensor<\n"
                    "      metal::remove_addrspace_t<decltype(p_reg)>, "
                    "decltype(v_tile_probe), float>();\n"
                    "  #pragma clang loop unroll(full)\n"
                    "  for (uint16_t i = 0; i < 16; ++i) o_acc",
                    d, "[i] = 0.0f;\n");
  }

  absl::StrAppend(&op_code, "\n  float m_prev0 = -1.0e10f, l_prev0 = 0.0f;\n"
                            "  float m_prev1 = -1.0e10f, l_prev1 = 0.0f;\n"
                            "  int kv_head = ",
                  (s.gqa_ratio > 1 ? absl::StrCat("Y0 / ", s.gqa_ratio) : "Y0"),
                  ";\n  int k_head_base = kv_head * ", s.k_stride_head,
                  ";\n  int v_head_base = kv_head * ", s.v_stride_head,
                  ";\n  int k_s = tid & 31;\n  int k_cg = tid >> 5;\n");
  absl::StrAppend(&op_code, "  int v_sub = tid >> 7;\n");
  if (s.slices == 16) {
    absl::StrAppend(
        &op_code,
        "  int v_blk2 = (tid & 127) >> 6;\n  int v_rem = tid & 63;\n"
        "  int v_c_slice = v_rem >> 2;\n"
        "  int v_k_sub = v_rem & 3;\n\n");
  } else {
    absl::StrAppend(&op_code,
                    "  int v_k_sub = tid & 3;\n"
                    "  int v_c_slice = (tid & 127) >> 2;\n\n");
  }

  // Main key loop: fast interior loop (when no external mask) + boundary tail.
  absl::StrAppend(&op_code, "  int key_base = 0;\n");
  if (!s.has_mask) {
    if (is_causal) {
      absl::StrAppend(&op_code,
                      "  int interior_end = min(X0 + q_start + 1, max_tokens)"
                      " - ",
                      kMppPrefillKeyBlock, ";\n");
    } else {
      absl::StrAppend(&op_code, "  int interior_end = max_tokens - ",
                      kMppPrefillKeyBlock, ";\n");
    }
    absl::StrAppend(&op_code,
                    "  for (; key_base <= interior_end; key_base += ",
                    kMppPrefillKeyBlock, ") {\n");
    AppendFlashPrefillMppKeyBlock(s, is_causal, /*is_interior=*/true, &op_code);
    absl::StrAppend(&op_code, "  }\n");
  }
  absl::StrAppend(&op_code, "  for (; key_base < max_tokens; key_base += ",
                  kMppPrefillKeyBlock, ") {\n");
  AppendFlashPrefillMppKeyBlock(s, is_causal, /*is_interior=*/false, &op_code);
  absl::StrAppend(&op_code, "  }\n\n");

  // Epilogue: normalize and write float4 slices directly from registers.
  absl::StrAppend(&op_code, R"(  const float inv_l0 = 1.0f / (l_prev0 + 1e-10f);
  const float inv_l1 = 1.0f / (l_prev1 + 1e-10f);
  if (Y_warp < dst_h) {
)");
  for (int sub = 0; sub < 2; ++sub) {
    const char* x_row = sub == 0 ? "X_row0" : "X_row1";
    const char* inv_l = sub == 0 ? "inv_l0" : "inv_l1";
    absl::StrAppend(&op_code, "    if (", x_row, " < valid_w) {\n");
    for (int d = 0; d < num_d_blocks; ++d) {
      for (int nt = 0; nt < 2; ++nt) {
        const int b = nt * 8 + sub * 4;
        absl::StrAppend(
            &op_code, "      {\n        float4 ov = float4(o_acc", d, "[",
            b + 0, "], o_acc", d, "[", b + 1, "], o_acc", d, "[", b + 2,
            "], o_acc", d, "[", b + 3, "]) * ", inv_l, ";\n"
            "        args.dst::type res = ucl::Convert<args.dst::type>(ov);\n"
            "        args.dst.Write(res, ",
            x_row, ", Y_warp, ", d * 8 + nt * 4,
            " + slice_sub_id);\n      }\n");
      }
    }
    absl::StrAppend(&op_code, "    } else if (", x_row,
                    " < dst_w) {\n      args.dst::type zero_value = "
                    "ucl::Convert<args.dst::type>(float4(0.0f));\n");
    for (int d = 0; d < num_d_blocks; ++d) {
      for (int nt = 0; nt < 2; ++nt) {
        absl::StrAppend(&op_code, "      args.dst.Write(zero_value, ", x_row,
                        ", Y_warp, ", d * 8 + nt * 4, " + slice_sub_id);\n");
      }
    }
    absl::StrAppend(&op_code, "    }\n");
  }
  absl::StrAppend(&op_code, "  }\n}\n");

  ResolveWaveSimd(gpu_info, &op_code);
  s.op->code_ = std::move(op_code);
  return std::move(s.op);
}

// Applies a BOOL attention mask to `logits`: `dst = mask ? logits : -10000`.
//
// This is an elementwise (linkable) operation, so `MergeNodes` fuses it into
// the epilogue of the operation producing `logits` (the QK^T GEMM) instead of
// running a separate pass over the logits like `GpuModelBuilder::SelectV2`.
// The mask is read with the standard elementwise broadcast rules, so a
// [1, 1, T, keys] mask applies to GQA-folded logits [b, kv_heads, gqa * T,
// keys] directly: folded row `w` reads mask row `w % T`, its query token.
::ml_drift::GpuModelBuilder::TensorHandle SelectBoolMask(
    ::ml_drift::GpuModelBuilder* model_builder,
    const ::ml_drift::GpuModelBuilder::TensorHandle& logits,
    const ::ml_drift::GpuModelBuilder::TensorHandle& mask) {
  ::ml_drift::ElementwiseDescriptor op_desc;
  // Use a large negative value to simulate -inf. std::limit<float>::min()
  // causes regression.
  op_desc.args.AddFloat("mask_value", -10000.0f,
                        logits.tensor_desc.GetDataType());
  op_desc.code = R"(
  out_value.x = in2_value.x ? in_value.x : args.mask_value;
  out_value.y = in2_value.y ? in_value.y : args.mask_value;
  out_value.z = in2_value.z ? in_value.z : args.mask_value;
  out_value.w = in2_value.w ? in_value.w : args.mask_value;
)";
  auto dst = model_builder->AddTensor(logits.tensor_desc);
  ::ml_drift::OperationDef definition;
  definition.src_tensors.push_back(logits.tensor_desc);
  definition.src_tensors.push_back(mask.tensor_desc);
  definition.dst_tensors.push_back(dst.tensor_desc);
  auto op = std::make_unique<::ml_drift::GPUOperation>(
      ::ml_drift::CreateGpuOperation(definition, std::move(op_desc),
                                     mask.tensor_desc.GetBHWCShape(),
                                     dst.tensor_desc.GetBHWCShape()));
  model_builder->AddGpuOperation({logits, mask}, {dst}, std::move(op),
                                 "sdpa_select_mask");
  return dst;
}

// Whether a mask of `mask_shape` applies directly to the GQA-folded logits
// [b, kv_heads, gqa_ratio * T, keys] of query `q_shape` [b, heads, T,
// head_dim]. A [*, 1, T, keys] (or [*, 1, 1, keys]) mask does: the elementwise
// width broadcast reads mask row `w % T`, the query token of folded row `w`.
// Other layouts (e.g. a mask per query head) need the logits unfolded to
// [b, heads, T, keys].
bool MaskAppliesToFoldedLogits(const ::ml_drift::BHWC& mask_shape,
                               const ::ml_drift::BHWC& q_shape) {
  return mask_shape.h == 1 && (mask_shape.w == 1 || mask_shape.w == q_shape.w);
}

// Builds the decomposed `softmax(q k^T [+ mask]) v` graph of
// `odml.sdpa_transposed` for `q_rows` [b, kv_heads, rows, head_dim]: the query
// heads of each GQA group folded into the rows of their K/V head, where `rows`
// holds whole query heads, i.e. is a multiple of the `q_shape.w` query tokens.
// `scale_k` and `scale_v` are the dequantization scales of INT8 K/V caches, or
// null for float caches. Returns the attention output
// [b, kv_heads, rows, head_dim].
absl::StatusOr<::ml_drift::GpuModelBuilder::TensorHandle> BuildDecomposedSdpa(
    const SdpaTransposedAttributes& attr, const ::ml_drift::BHWC& q_shape,
    const ::ml_drift::GpuModelBuilder::TensorHandle& q_rows,
    const ::ml_drift::GpuModelBuilder::TensorHandle& k,
    const ::ml_drift::GpuModelBuilder::TensorHandle& v,
    const ::ml_drift::GpuModelBuilder::TensorHandle* mask,
    const ::ml_drift::GpuModelBuilder::TensorHandle* param_tensor,
    const ::ml_drift::GpuModelBuilder::TensorHandle* scale_k,
    const ::ml_drift::GpuModelBuilder::TensorHandle* scale_v,
    ::ml_drift::GpuModelBuilder* model_builder) {
  const ::ml_drift::BHWC k_shape = k.tensor_desc.GetBHWCShape();
  const int gqa_ratio = q_shape.h / k_shape.h;

  ::ml_drift::GpuModelBuilder::TensorHandle logits;
  if (scale_k != nullptr) {
    // Q * K^T with the raw int8 cache bytes as external weights, dequantized
    // in the kernel with one scale per cache slot. Without a zero-point tensor
    // the weights are decoded as `(byte - 128) * scale`, matching the offset
    // binary encoding written by the AddValuesToCache kernel.
    ::ml_drift::ConvRuntimeCheckDesc bmm1_runtime_check;
    if (param_tensor != nullptr) {
      bmm1_runtime_check.dst_end_ch_index = attr.runtime_check.src_end_ch_index;
    }
    const ::ml_drift::GpuModelBuilder::Weights bmm1_external_weights =
        ::ml_drift::CreateExternalWeights(
            k, attr.bmm1_weights.desc, attr.bmm1_weights.weights_shape,
            ::ml_drift::OHWI(attr.bmm1_weights.weights_shape.o, 1, 1, 1),
            scale_k);
    logits = model_builder->FullyConnectedInt8ExternalWeights(
        q_rows, bmm1_external_weights, /*biases=*/nullptr,
        /*src_exp=*/nullptr, bmm1_runtime_check, param_tensor);
  } else if (attr.from_cache_update) {
    ::ml_drift::WeightsDescription bmm1_desc = attr.bmm1_weights.desc;
    bmm1_desc.type = q_rows.tensor_desc.GetDataType();
    const ::ml_drift::GpuModelBuilder::Weights bmm1_external_weights =
        ::ml_drift::CreateExternalWeights(k, bmm1_desc,
                                          attr.bmm1_weights.weights_shape);

    ::ml_drift::ConvRuntimeCheckDesc bmm1_runtime_check;
    if (param_tensor != nullptr) {
      bmm1_runtime_check.dst_end_ch_index = attr.runtime_check.src_end_ch_index;
    }

    ABSL_ASSIGN_OR_RETURN(
        logits, model_builder->FullyConnectedExternalWeights(
                    q_rows, bmm1_external_weights, /*biases=*/nullptr,
                    /*src_exp=*/nullptr, bmm1_runtime_check, param_tensor));
  } else {
    ::ml_drift::BatchedMatMulAttributes bmm1_attr;
    bmm1_attr.transpose_left = false;
    bmm1_attr.transpose_right = true;
    ::ml_drift::ConvRuntimeCheckDesc bmm1_runtime_check;
    if (param_tensor != nullptr) {
      bmm1_runtime_check.dst_end_ch_index = attr.runtime_check.src_end_ch_index;
    }
    ABSL_ASSIGN_OR_RETURN(
        logits, model_builder->BatchedMatMul(q_rows, k, bmm1_attr,
                                             /*src_exp=*/nullptr,
                                             bmm1_runtime_check, param_tensor));
  }

  if (attr.softcap.has_value() && *attr.softcap > 0.0f) {
    const float cap_val = *attr.softcap;
    logits = model_builder->Multiplication(logits, 1.0f / cap_val);
    logits =
        model_builder->Elementwise(logits, ::ml_drift::OperationType::kTanh);
    logits = model_builder->Multiplication(logits, cap_val);
  }

  if (mask != nullptr) {
    const bool reshape_logits_for_mask =
        gqa_ratio > 1 &&
        !MaskAppliesToFoldedLogits(mask->tensor_desc.GetBHWCShape(), q_shape);
    if (reshape_logits_for_mask) {
      if (q_rows.tensor_desc.GetBHWCShape().w != gqa_ratio * q_shape.w) {
        return absl::InternalError(
            "A mask per query head needs the rows of all query heads.");
      }
      logits = model_builder->Reshape(
          logits, ::ml_drift::BHWC(q_shape.b, q_shape.h, q_shape.w, k_shape.w));
    }
    // Both ops are elementwise, so they get fused into the epilogue of the
    // operation producing `logits`.
    if (mask->tensor_desc.GetDataType() == ::ml_drift::DataType::kBool) {
      logits = SelectBoolMask(model_builder, logits, *mask);
    } else {
      ::ml_drift::GpuModelBuilder::TensorHandle mask_for_add = *mask;
      if (mask_for_add.tensor_desc.GetDataType() !=
          logits.tensor_desc.GetDataType()) {
        mask_for_add =
            model_builder->Cast(mask_for_add, logits.tensor_desc.GetDataType());
      }
      logits = model_builder->Add(logits, mask_for_add);
    }
    if (reshape_logits_for_mask) {
      logits = model_builder->Reshape(
          logits, ::ml_drift::BHWC(q_shape.b, k_shape.h, gqa_ratio * q_shape.w,
                                   k_shape.w));
    }
  }

  ::ml_drift::SoftmaxRuntimeCheckDesc softmax_runtime_check;
  if (param_tensor != nullptr) {
    softmax_runtime_check.end_ch_index = attr.runtime_check.src_end_ch_index;
  }
  ::ml_drift::ConvRuntimeCheckDesc bmm2_runtime_check;
  if (param_tensor != nullptr) {
    bmm2_runtime_check.src_end_ch_index = attr.runtime_check.src_end_ch_index;
  }

  if (scale_v != nullptr) {
    // P * V with the raw int8 cache bytes as external weights, dequantized in
    // the kernel with one scale per head_dim element (see the Q * K^T matmul
    // above for the byte encoding).
    auto sfmx_partial = model_builder->SoftmaxReduce(
        logits, softmax_runtime_check, param_tensor);
    const ::ml_drift::GpuModelBuilder::Weights bmm2_external_weights =
        ::ml_drift::CreateExternalWeights(
            v, attr.bmm2_weights.desc, attr.bmm2_weights.weights_shape,
            ::ml_drift::OHWI(attr.bmm2_weights.weights_shape.o, 1, 1, 1),
            scale_v);
    return model_builder->FullyConnectedInt8ExternalWeights(
        logits, bmm2_external_weights, /*biases=*/nullptr, &sfmx_partial,
        bmm2_runtime_check, param_tensor);
  }
  if (attr.from_cache_update) {
    auto sfmx_partial = model_builder->SoftmaxReduce(
        logits, softmax_runtime_check, param_tensor);

    ::ml_drift::WeightsDescription bmm2_desc = attr.bmm2_weights.desc;
    bmm2_desc.type = logits.tensor_desc.GetDataType();
    const ::ml_drift::GpuModelBuilder::Weights bmm2_external_weights =
        ::ml_drift::CreateExternalWeights(v, bmm2_desc,
                                          attr.bmm2_weights.weights_shape);
    return model_builder->FullyConnectedExternalWeights(
        logits, bmm2_external_weights, /*biases=*/nullptr, &sfmx_partial,
        bmm2_runtime_check, param_tensor);
  }

  auto probs =
      model_builder->Softmax(logits, softmax_runtime_check, param_tensor);
  ::ml_drift::BatchedMatMulAttributes bmm2_attr;
  bmm2_attr.transpose_left = false;
  bmm2_attr.transpose_right = true;
  return model_builder->BatchedMatMul(probs, v, bmm2_attr, /*src_exp=*/nullptr,
                                      bmm2_runtime_check, param_tensor);
}

class UnpackInt4KvCacheToInt8Op : public ::ml_drift::GPUOperation {
 public:
  UnpackInt4KvCacheToInt8Op(int cache_size, int kv_heads, int half_slices)
      : cache_size_(cache_size),
        kv_heads_(kv_heads),
        half_slices_(half_slices) {}

  ::ml_drift::int3 GetGridSize() const override {
    return ::ml_drift::int3(cache_size_, kv_heads_, half_slices_);
  }

  UnpackInt4KvCacheToInt8Op(UnpackInt4KvCacheToInt8Op&&) = default;
  UnpackInt4KvCacheToInt8Op& operator=(UnpackInt4KvCacheToInt8Op&&) = default;
  UnpackInt4KvCacheToInt8Op(const UnpackInt4KvCacheToInt8Op&) = delete;
  UnpackInt4KvCacheToInt8Op& operator=(const UnpackInt4KvCacheToInt8Op&) =
      delete;

 private:
  int cache_size_ = 1;
  int kv_heads_ = 1;
  int half_slices_ = 1;
};

// One dequantization scale per output channel of a matmul that reads a
// symmetric per-tensor quantized K/V cache as external weights.
::ml_drift::Tensor<::ml_drift::Linear, ::ml_drift::DataType::kFloat32>
BroadcastScale(float scale, int channels) {
  ::ml_drift::Tensor<::ml_drift::Linear, ::ml_drift::DataType::kFloat32>
      scale_tensor;
  scale_tensor.shape = ::ml_drift::Linear(channels);
  scale_tensor.data = std::vector<float>(channels, scale);
  return scale_tensor;
}

// Writes `result` to the output tensor `output_id`, casting it to the output
// data type first: a dequantized INT8 query inside a mixed-precision partition
// is FLOAT32 on the GPU, whereas the attention output tensor can be FLOAT16.
absl::Status UpdateOutputTensorWithCast(
    ::ml_drift::GpuModelBuilder::TensorHandle result, uint32_t output_id,
    ::ml_drift::DataType output_dtype,
    ::ml_drift::GpuModelBuilder* model_builder) {
  if (result.tensor_desc.GetDataType() != output_dtype) {
    result = model_builder->Cast(result, output_dtype);
  }
  return model_builder->UpdateOutputTensor(result, output_id);
}

}  // namespace

std::unique_ptr<::ml_drift::GPUOperation> CreateUnpackInt4KvCacheToInt8(
    const ::ml_drift::TensorDescriptor& src_k,
    const ::ml_drift::TensorDescriptor& src_v,
    const ::ml_drift::TensorDescriptor& dst_k,
    const ::ml_drift::TensorDescriptor& dst_v,
    const ::ml_drift::TensorDescriptor* params, int param_index,
    int empty_end_tokens) {
  const ::ml_drift::BHWC dst_k_shape = dst_k.GetBHWCShape();
  const int kv_heads = dst_k_shape.h;
  const int cache_size = dst_k_shape.w;
  const int half_slices = dst_k_shape.c / 8;

  UnpackInt4KvCacheToInt8Op op(cache_size, kv_heads, half_slices);
  op.args_.AddInt("cache_size", cache_size);
  op.args_.AddInt("kv_heads", kv_heads);
  op.args_.AddInt("half_slices", half_slices);
  op.AddSrcTensor("src_k", src_k);
  op.AddSrcTensor("src_v", src_v);
  if (params != nullptr) {
    op.args_.AddInt("param_index", param_index);
    op.args_.AddInt("empty_end_tokens", empty_end_tokens);
    op.AddSrcTensor("params", *params);
  }
  op.AddDstTensor("dst_k", dst_k);
  op.AddDstTensor("dst_v", dst_v);

  std::string c = R"(
MAIN_FUNCTION($0) {
  int X = ucl::GetGlobalId<0>();
  int Y = ucl::GetGlobalId<1>();
  int Z = ucl::GetGlobalId<2>();
  if (X >= args.cache_size || Y >= args.kv_heads || Z >= args.half_slices) {
    return;
  }
)";
  if (params != nullptr) {
    absl::StrAppend(
        &c, R"(  {
    int param_slice = args.param_index / 4;
    int param_comp = args.param_index % 4;
    float4 p_vec = ucl::Convert<float4>(args.params.Read(0, 0, param_slice, 0));
    float p_raw = p_vec.x;
    if (param_comp == 1) {
      p_raw = p_vec.y;
    } else if (param_comp == 2) {
      p_raw = p_vec.z;
    } else if (param_comp == 3) {
      p_raw = p_vec.w;
    }
    int valid_tokens = ucl::Convert<int>(p_raw);
    int end_tokens = args.empty_end_tokens;
    if (valid_tokens > 0) {
      int aligned = ((valid_tokens + )",
        ::ml_drift::ConvRuntimeCheckDesc::kChannelsAlignment - 1, ") / ",
        ::ml_drift::ConvRuntimeCheckDesc::kChannelsAlignment, ") * ",
        ::ml_drift::ConvRuntimeCheckDesc::kChannelsAlignment, R"(;
      end_tokens = min(args.cache_size, aligned);
    }
    if (X >= end_tokens) {
      return;
    }
  }
)");
  }
  absl::StrAppend(&c, R"(  int c_slices = (args.cache_size + 3) / 4;
  int x_slice = X / 4;
  int x_rem = X % 4;
  int h_slices_in = args.half_slices;
  int h_slices_out = args.half_slices * 2;
  {
    int k_in_idx = ((Y * h_slices_in + Z) * c_slices + x_slice) * 4 + x_rem;
    uint4 u_k = ucl::Convert<uint4>(args.src_k.Read(k_in_idx));
    uint4 k_lo_u = (u_k & ucl::Init<uint4>(15u)) + ucl::Init<uint4>(120u);
    uint4 k_hi_u =
        ((u_k / ucl::Init<uint4>(16u)) & ucl::Init<uint4>(15u)) +
        ucl::Init<uint4>(120u);
    uchar4 k_lo = ucl::Convert<uchar4>(k_lo_u);
    uchar4 k_hi = ucl::Convert<uchar4>(k_hi_u);
    int k_out0 = ((Y * h_slices_out + Z * 2) * c_slices + x_slice) * 4 + x_rem;
    int k_out1 =
        ((Y * h_slices_out + (Z * 2 + 1)) * c_slices + x_slice) * 4 + x_rem;
    args.dst_k.WriteLinear(k_lo, k_out0);
    args.dst_k.WriteLinear(k_hi, k_out1);
  }
  {
    int v_in_idx = ((Y * c_slices + x_slice) * h_slices_in + Z) * 4 + x_rem;
    uint4 u_v = ucl::Convert<uint4>(args.src_v.Read(v_in_idx));
    uint4 v_lo_u = (u_v & ucl::Init<uint4>(15u)) + ucl::Init<uint4>(120u);
    uint4 v_hi_u =
        ((u_v / ucl::Init<uint4>(16u)) & ucl::Init<uint4>(15u)) +
        ucl::Init<uint4>(120u);
    uchar4 v_lo = ucl::Convert<uchar4>(v_lo_u);
    uchar4 v_hi = ucl::Convert<uchar4>(v_hi_u);
    int v_out0 = ((Y * c_slices + x_slice) * h_slices_out + Z * 2) * 4 + x_rem;
    int v_out1 =
        ((Y * c_slices + x_slice) * h_slices_out + (Z * 2 + 1)) * 4 + x_rem;
    args.dst_v.WriteLinear(v_lo, v_out0);
    args.dst_v.WriteLinear(v_hi, v_out1);
  }
}
)");
  op.code_ = std::move(c);
  return std::make_unique<UnpackInt4KvCacheToInt8Op>(std::move(op));
}

uint64_t UnpackedInt4KvCacheBudgetBytes(const ::ml_drift::GpuInfo& gpu_info) {
  uint64_t budget = gpu_info.IsMobileGpu()
                        ? kMaxMobileUnpackedInt4KvCacheBytes
                        : kMaxDesktopUnpackedInt4KvCacheBytes;
  const uint64_t max_alloc = gpu_info.GetMaxMemoryAllocationSize();
  if (max_alloc > 0) {
    budget = std::min(budget, max_alloc);
  }
  return budget;
}

namespace {

// Whether `builder` holds a tensor with the ID, descriptor, and shape of the
// cached handle `expected`.
bool HasMatchingCachedTensor(
    const ::ml_drift::GpuModelBuilder& builder,
    const ::ml_drift::GpuModelBuilder::TensorHandle& expected) {
  auto actual = builder.GetTensor(expected.id);
  return actual.ok() && actual->tensor_desc == expected.tensor_desc &&
         actual->tensor_desc.GetBHWDCShape() ==
             expected.tensor_desc.GetBHWDCShape();
}

// Drops the entries of `cache` and makes `builder` its active builder.
void ResetUnpackedInt4KvCache(const ::ml_drift::GpuModelBuilder* builder,
                              UnpackedInt4KvCache* cache) {
  cache->Clear();
  cache->active_builder = builder;
}

// Returns the unpacked K/V pair that `cache` holds for `key` in `builder`, or
// `std::nullopt` when the caller has to unpack the pair. Resets `cache` first
// when its entries belong to another builder.
std::optional<UnpackedInt4KvCachePair> FindUnpackedInt4KvCachePair(
    const ::ml_drift::GpuModelBuilder* builder,
    const UnpackedInt4KvCacheKey& key, UnpackedInt4KvCache* cache) {
  if (cache->active_builder != builder) {
    ResetUnpackedInt4KvCache(builder, cache);
  } else if (!cache->entries.empty()) {
    // Probe one cached pair to detect a fresh builder reusing the previous
    // builder's stack address without an explicit `Clear()`. This is best
    // effort; callers must `Clear()` the cache before each new builder.
    const auto& sample = cache->entries.begin()->second;
    if (!HasMatchingCachedTensor(*builder, sample.k) ||
        !HasMatchingCachedTensor(*builder, sample.v)) {
      ResetUnpackedInt4KvCache(builder, cache);
    }
  }
  const auto it = cache->entries.find(key);
  if (it == cache->entries.end()) {
    return std::nullopt;
  }
  if (HasMatchingCachedTensor(*builder, it->second.k) &&
      HasMatchingCachedTensor(*builder, it->second.v)) {
    return it->second;
  }
  ResetUnpackedInt4KvCache(builder, cache);
  return std::nullopt;
}

// Stores `pair`, whose two tensors take `pair_bytes` bytes, in `cache` under
// `key`, unless that would exceed the byte budget of `cache`.
void StoreUnpackedInt4KvCachePair(const ::ml_drift::GpuInfo& gpu_info,
                                  const UnpackedInt4KvCacheKey& key,
                                  const UnpackedInt4KvCachePair& pair,
                                  uint64_t pair_bytes,
                                  UnpackedInt4KvCache* cache) {
  const uint64_t budget_bytes = cache->max_bytes_override.value_or(
      UnpackedInt4KvCacheBudgetBytes(gpu_info));
  if (pair_bytes <= budget_bytes &&
      cache->cached_bytes <= budget_bytes - pair_bytes) {
    cache->entries.emplace(key, pair);
    cache->cached_bytes += pair_bytes;
  }
}

}  // namespace

absl::Status BuildSdpaTransposedGpuGraph(
    const std::vector<uint32_t>& input_ids, uint32_t output_id,
    const SdpaTransposedAttributes& attr,
    ::ml_drift::GpuModelBuilder* model_builder,
    uint64_t max_decomposed_score_bytes,
    uint64_t max_decomposed_score_chunk_bytes,
    UnpackedInt4KvCache* unpacked_int4_kv_cache) {
  if (input_ids.size() < 3) {
    return absl::InvalidArgumentError(
        "SDPA transposed expects at least 3 inputs (Q, K, V).");
  }

  ABSL_ASSIGN_OR_RETURN(auto q, model_builder->GetTensor(input_ids[0]));
  ABSL_ASSIGN_OR_RETURN(auto k, model_builder->GetTensor(input_ids[1]));
  ABSL_ASSIGN_OR_RETURN(auto v, model_builder->GetTensor(input_ids[2]));
  ABSL_ASSIGN_OR_RETURN(auto output_ref, model_builder->GetTensor(output_id));

  const ::ml_drift::DataType output_dtype =
      output_ref.tensor_desc.GetDataType();
  if (!::ml_drift::IsFloatType(output_dtype)) {
    return absl::InvalidArgumentError(
        "SDPA transposed expects a float output tensor.");
  }
  if (q.tensor_desc.GetDataType() == ::ml_drift::DataType::kInt8) {
    if (!attr.scale_q.has_value() || !std::isfinite(*attr.scale_q) ||
        *attr.scale_q <= 0.0f) {
      return absl::InvalidArgumentError(
          "SDPA transposed expects a finite positive scale_q for INT8 query "
          "tensors.");
    }
    const ::ml_drift::DataType compute_dtype =
        ::ml_drift::IsFloatType(k.tensor_desc.GetDataType())
            ? k.tensor_desc.GetDataType()
            : output_dtype;
    q = model_builder->Cast(q, ::ml_drift::DataType::kFloat32);
    q = model_builder->Multiplication(q, *attr.scale_q);
    if (compute_dtype != ::ml_drift::DataType::kFloat32) {
      q = model_builder->Cast(q, compute_dtype);
    }
  } else if (attr.scale_q.has_value()) {
    return absl::InvalidArgumentError(
        "SDPA transposed received scale_q for a non-INT8 query tensor.");
  } else if (::ml_drift::IsFloatType(q.tensor_desc.GetDataType()) &&
             ::ml_drift::IsFloatType(k.tensor_desc.GetDataType()) &&
             q.tensor_desc.GetDataType() != k.tensor_desc.GetDataType()) {
    q = model_builder->Cast(q, k.tensor_desc.GetDataType());
  }

  const ::ml_drift::TensorDescriptor* mask_desc = nullptr;
  ::ml_drift::GpuModelBuilder::TensorHandle mask;
  const ::ml_drift::TensorDescriptor* param_desc = nullptr;
  ::ml_drift::GpuModelBuilder::TensorHandle param_tensor;

  if (input_ids.size() == 4) {
    ABSL_ASSIGN_OR_RETURN(auto mask_or_param,
                          model_builder->GetTensor(input_ids[3]));
    if (mask_or_param.tensor_desc.GetDataType() ==
        ::ml_drift::DataType::kInt32) {
      param_tensor = mask_or_param;
      param_desc = &param_tensor.tensor_desc;
    } else {
      mask = mask_or_param;
      mask_desc = &mask.tensor_desc;
    }
  } else if (input_ids.size() > 4) {
    ABSL_ASSIGN_OR_RETURN(mask, model_builder->GetTensor(input_ids[3]));
    mask_desc = &mask.tensor_desc;
    ABSL_ASSIGN_OR_RETURN(param_tensor, model_builder->GetTensor(input_ids[4]));
    param_desc = &param_tensor.tensor_desc;
  }

  const ::ml_drift::BHWC q_shape = q.tensor_desc.GetBHWCShape();
  const ::ml_drift::BHWC k_cache_shape = k.tensor_desc.GetBHWCShape();
  const ::ml_drift::BHWC v_cache_shape = v.tensor_desc.GetBHWCShape();
  const bool supports_fused_kernels =
      SupportsFusedSdpaKernels(model_builder->gpu_info());

  // INT8 and INT4 symmetric per-tensor quantized K/V caches arrive as kUint8
  // byte tensors with dequantization scales `SdpaTransposedAttributes::scale_k`
  // and `scale_v`. They take the decomposed FullyConnected path below, so the
  // fused Flash kernels are skipped.
  const bool quant_k =
      k.tensor_desc.GetDataType() == ::ml_drift::DataType::kUint8;
  const bool quant_v =
      v.tensor_desc.GetDataType() == ::ml_drift::DataType::kUint8;
  if (quant_k != attr.scale_k.has_value() ||
      quant_v != attr.scale_v.has_value()) {
    return absl::InvalidArgumentError(
        "SDPA transposed expects dequantization scales exactly for quantized "
        "K/V caches.");
  }
  if (quant_k != quant_v) {
    return absl::InvalidArgumentError(
        "SDPA transposed expects both or none of the K/V caches to be "
        "quantized.");
  }
  const bool quant_kv = quant_k && quant_v;
  const bool int4_kv = attr.kv_cache_dtype == ::ml_drift::DataType::kInt4;
  if (quant_kv != (int4_kv ||
                   attr.kv_cache_dtype == ::ml_drift::DataType::kInt8) ||
      (!quant_kv && attr.kv_cache_dtype != ::ml_drift::DataType::kUnknown)) {
    return absl::InvalidArgumentError(
        "SDPA transposed expects kv_cache_dtype kInt8 or kInt4 exactly for "
        "kUint8 K/V cache descriptors.");
  }
  if (quant_kv &&
      (!std::isfinite(*attr.scale_k) || *attr.scale_k <= 0.0f ||
       !std::isfinite(*attr.scale_v) || *attr.scale_v <= 0.0f)) {
    return absl::InvalidArgumentError(
        "SDPA transposed expects finite positive scale_k and scale_v.");
  }
  if (quant_kv && !attr.from_cache_update) {
    return absl::InvalidArgumentError(
        "SDPA transposed expects quantized K/V caches in the odml.cache_update "
        "layout.");
  }
  if (int4_kv) {
    if (k.tensor_desc.GetStorageType() !=
            ::ml_drift::TensorStorageType::kBuffer ||
        v.tensor_desc.GetStorageType() !=
            ::ml_drift::TensorStorageType::kBuffer) {
      return absl::InvalidArgumentError(
          "SDPA transposed expects INT4 K/V caches in BUFFER storage.");
    }
    if (q_shape.c <= 0 || q_shape.c % 8 != 0 || k_cache_shape.w <= 0 ||
        k_cache_shape.w % 4 != 0 || k_cache_shape.c * 2 != q_shape.c ||
        v_cache_shape.h != k_cache_shape.h ||
        v_cache_shape.w * 2 != q_shape.c ||
        v_cache_shape.c != k_cache_shape.w) {
      return absl::InvalidArgumentError(
          "SDPA transposed packed INT4 K/V cache shapes do not match query.");
    }
  }

  // The fused Flash-Attention prefill kernel indexes K and V directly in the
  // packed 4D layout produced by `odml.cache_update`, so it requires
  // `from_cache_update` and float BUFFER storage. It also uses wave-matrix MMA
  // and 32-lane wave-SIMD intrinsics covering at most 32 channel slices
  // (head_dim <= 128), and reads whole GQA groups and 4-key blocks of the
  // cache (`IsSupportedFlashPrefillShape`). Everything else falls back to the
  // multi-op graph below.
  const bool is_supported_flash_prefill =
      attr.is_prefill && attr.from_cache_update && !quant_kv &&
      IsSupportedFlashPrefillShape(q_shape, k_cache_shape) &&
      IsSupportedFlashMask(q_shape, k_cache_shape, mask_desc) &&
      k.tensor_desc.GetStorageType() ==
          ::ml_drift::TensorStorageType::kBuffer &&
      v.tensor_desc.GetStorageType() ==
          ::ml_drift::TensorStorageType::kBuffer &&
      supports_fused_kernels &&
      SupportsWaveMatrixPrefill(model_builder->gpu_info());

  if (is_supported_flash_prefill) {
    auto dst =
        model_builder->AddTensor(q_shape, q.tensor_desc.GetDataType());
    const bool use_mpp =
        SupportsMetal4MppFlashPrefill(model_builder->gpu_info(), q_shape);
    auto op = use_mpp ? CreateFusedFlashAttentionPrefillMpp(
                            model_builder->gpu_info(), q.tensor_desc,
                            k.tensor_desc, v.tensor_desc, mask_desc, param_desc,
                            dst.tensor_desc, attr)
                      : CreateFusedFlashAttentionPrefill(
                            model_builder->gpu_info(), q.tensor_desc,
                            k.tensor_desc, v.tensor_desc, mask_desc, param_desc,
                            dst.tensor_desc, attr);
    std::vector<::ml_drift::GpuModelBuilder::TensorHandle> src_tensors = {q, k,
                                                                          v};
    if (mask_desc) src_tensors.push_back(mask);
    if (param_desc) src_tensors.push_back(param_tensor);
    model_builder->AddGpuOperation(
        src_tensors, {dst}, std::move(op),
        use_mpp ? "flash_prefill_sdpa_mpp" : "flash_prefill_sdpa");
    return UpdateOutputTensorWithCast(dst, output_id, output_dtype,
                                      model_builder);
  }

  // The work-group Flash-Decode kernel processes one query token per work group
  // across the GQA sibling heads of a K/V head. It runs:
  // - Decode, when `UsesFlashDecodeForShape` holds.
  // - Prefill on backends without the MMA prefill kernel (OpenCL, WebGPU),
  //   when `UsesWorkGroupFlashPrefill` holds, i.e. the `[1, H, T, S]` score
  //   tensor of the decomposed graph would exceed its memory budget.
  // A pruned BOOL causal mask (`is_causal` without a mask) always needs a fused
  // kernel, since the decomposed graph can not bound the keys from `params`.
  const bool is_pruned_causal_mask = attr.is_causal && mask_desc == nullptr;
  bool use_work_group_kernel = false;
  if (!attr.is_prefill) {
    use_work_group_kernel = is_pruned_causal_mask ||
                            UsesFlashDecodeForShape(model_builder->gpu_info(),
                                                    q_shape, k_cache_shape);
  } else if (!SupportsWaveMatrixPrefill(model_builder->gpu_info())) {
    use_work_group_kernel =
        is_pruned_causal_mask ||
        (q_shape.w == 1 ? UsesFlashDecodeForShape(model_builder->gpu_info(),
                                                  q_shape, k_cache_shape)
                        : UsesWorkGroupFlashPrefill(
                              model_builder->gpu_info(), q_shape, k_cache_shape,
                              max_decomposed_score_bytes));
  }
  const bool is_supported_flash_decode =
      attr.from_cache_update && use_work_group_kernel &&
      supports_fused_kernels &&
      IsSupportedFlashDecode(model_builder->gpu_info(), q_shape, k.tensor_desc,
                             v.tensor_desc, mask_desc);

  if (is_supported_flash_decode) {
    const ::ml_drift::BHWC output_shape = output_ref.tensor_desc.GetBHWCShape();
    const bool is_flattened_dst =
        output_shape.h == 1 && output_shape.c == q_shape.h * q_shape.c;
    auto dst = model_builder->AddTensor(
        is_flattened_dst ? output_shape : q_shape, q.tensor_desc.GetDataType());
    std::vector<::ml_drift::GpuModelBuilder::TensorHandle> src_tensors = {q, k,
                                                                          v};
    if (mask_desc) src_tensors.push_back(mask);
    if (param_desc) src_tensors.push_back(param_tensor);
    const FlashDecodeConfig decode_config = GetFlashDecodeConfig(
        model_builder->gpu_info(), q_shape, k.tensor_desc.GetBHWCShape());
    const char* const op_name =
        attr.is_prefill ? "flash_prefill_sdpa_wg" : "flash_decode_sdpa";
    if (decode_config.splits > 1) {
      const int slices = q_shape.c / 4;
      auto part = model_builder->AddTensor(
          ::ml_drift::BHWC(1, q_shape.h, q_shape.w * decode_config.splits,
                           (slices + 1) * 4),
          ::ml_drift::DataType::kFloat32);
      ABSL_ASSIGN_OR_RETURN(
          auto op, CreateFusedFlashDecodeSdpa(
                       model_builder->gpu_info(), q.tensor_desc, k.tensor_desc,
                       v.tensor_desc, mask_desc, param_desc, part.tensor_desc,
                       attr, is_flattened_dst, decode_config));
      model_builder->AddGpuOperation(src_tensors, {part}, std::move(op),
                                     absl::StrCat(op_name, "_split"));
      auto combine = CreateFusedFlashDecodeCombine(
          part.tensor_desc, dst.tensor_desc, slices, q_shape.h,
          decode_config.splits, is_flattened_dst);
      model_builder->AddGpuOperation({part}, {dst}, std::move(combine),
                                     absl::StrCat(op_name, "_combine"));
      return UpdateOutputTensorWithCast(dst, output_id, output_dtype,
                                      model_builder);
    }
    ABSL_ASSIGN_OR_RETURN(
        auto op, CreateFusedFlashDecodeSdpa(
                     model_builder->gpu_info(), q.tensor_desc, k.tensor_desc,
                     v.tensor_desc, mask_desc, param_desc, dst.tensor_desc,
                     attr, is_flattened_dst, decode_config));
    model_builder->AddGpuOperation(src_tensors, {dst}, std::move(op), op_name);
    return UpdateOutputTensorWithCast(dst, output_id, output_dtype,
                                      model_builder);
  }

  // The parsers prune the BOOL causal mask only when `UsesFusedSdpaKernel`
  // holds, i.e. when one of the fused kernels above enforces causality from
  // `params`. The decomposed graph below has no such bound, so reaching it
  // without the mask would silently attend to future and stale cache entries.
  if (attr.is_causal && attr.from_cache_update && mask_desc == nullptr &&
      param_desc != nullptr) {
    const ::ml_drift::BHWC k_bhwc = k.tensor_desc.GetBHWCShape();
    return absl::FailedPreconditionError(absl::StrCat(
        "odml.sdpa_transposed: the BOOL causal mask was pruned, but no fused "
        "SDPA kernel supports this op (is_prefill=",
        attr.is_prefill ? "true" : "false", ", q heads/tokens/dim=", q_shape.h,
        "/", q_shape.w, "/", q_shape.c, ", kv heads/cache=", k_bhwc.h, "/",
        k_bhwc.w,
        "; K/V must be BUFFER tensors). The parser and "
        "BuildSdpaTransposedGpuGraph disagree."));
  }

  ::ml_drift::GpuModelBuilder::TensorHandle k_for_bmm = k;
  ::ml_drift::GpuModelBuilder::TensorHandle v_for_bmm = v;
  if (int4_kv) {
    // TODO(b/585686521): Unpack the INT4 nibbles inside the K/V matmuls. For
    // now, the packed caches are expanded into transient INT8 caches (2x the
    // packed size, plus one pass over the active cache slots) so that the
    // existing `FullyConnectedInt8ExternalWeights` kernels read them unchanged.
    // Reuse an already-unpacked pair when multiple KV-shared layers read the
    // exact same packed cache tensors and runtime slot bound.
    const bool bound_by_params =
        param_desc != nullptr &&
        attr.runtime_check.src_end_ch_index.has_value();
    const int param_index =
        bound_by_params ? *attr.runtime_check.src_end_ch_index : 0;
    const UnpackedInt4KvCacheKey cache_key{
        .k_id = k.id,
        .v_id = v.id,
        .param_id = bound_by_params ? param_tensor.id : 0,
        .bound_by_params = bound_by_params,
        .param_index = param_index,
    };
    std::optional<UnpackedInt4KvCachePair> cached_pair;
    if (unpacked_int4_kv_cache != nullptr) {
      cached_pair = FindUnpackedInt4KvCachePair(model_builder, cache_key,
                                                unpacked_int4_kv_cache);
    }
    if (cached_pair.has_value()) {
      k_for_bmm = cached_pair->k;
      v_for_bmm = cached_pair->v;
    } else {
      auto unpacked_k = model_builder->AddTensor(
          k_cache_shape.b, k_cache_shape.h, k_cache_shape.w, q_shape.c,
          ::ml_drift::TensorStorageType::kBuffer, ::ml_drift::DataType::kUint8);
      auto unpacked_v = model_builder->AddTensor(
          v_cache_shape.b, v_cache_shape.h, q_shape.c, v_cache_shape.c,
          ::ml_drift::TensorStorageType::kBuffer, ::ml_drift::DataType::kUint8);
      // The unpacked slots match the slots read by the matmuls, which bound
      // them by the same active tokens in `params`.
      auto unpack_op = CreateUnpackInt4KvCacheToInt8(
          k.tensor_desc, v.tensor_desc, unpacked_k.tensor_desc,
          unpacked_v.tensor_desc, bound_by_params ? param_desc : nullptr,
          param_index, /*empty_end_tokens=*/k_cache_shape.w);
      std::vector<::ml_drift::GpuModelBuilder::TensorHandle> unpack_srcs = {k,
                                                                            v};
      if (bound_by_params) {
        unpack_srcs.push_back(param_tensor);
      }
      model_builder->AddGpuOperation(unpack_srcs, {unpacked_k, unpacked_v},
                                     std::move(unpack_op),
                                     "unpack_int4_kv_cache");
      if (unpacked_int4_kv_cache != nullptr) {
        const uint64_t k_bytes = static_cast<uint64_t>(k_cache_shape.b) *
                                 k_cache_shape.h * k_cache_shape.w * q_shape.c;
        const uint64_t v_bytes = static_cast<uint64_t>(v_cache_shape.b) *
                                 v_cache_shape.h * q_shape.c * v_cache_shape.c;
        StoreUnpackedInt4KvCachePair(
            model_builder->gpu_info(), cache_key,
            UnpackedInt4KvCachePair{unpacked_k, unpacked_v}, k_bytes + v_bytes,
            unpacked_int4_kv_cache);
      }
      k_for_bmm = unpacked_k;
      v_for_bmm = unpacked_v;
    }
  }

  const auto k_shape = k_for_bmm.tensor_desc.GetBHWCShape();
  if (k_shape.h <= 0 || q_shape.h < k_shape.h || q_shape.h % k_shape.h != 0) {
    return absl::InvalidArgumentError(
        "Query heads must be a positive multiple of KV heads.");
  }
  const int gqa_ratio = q_shape.h / k_shape.h;

  ::ml_drift::GpuModelBuilder::TensorHandle q_for_bmm1 = q;
  // TODO(b/403337563): Remove this Reshape when storage type is BUFFER, since
  // folding gqa_ratio from H into W preserves the 1D DSHWBC4 buffer memory
  // layout.
  if (gqa_ratio > 1) {
    q_for_bmm1 = model_builder->Reshape(
        q, ::ml_drift::BHWC(q_shape.b, k_shape.h, gqa_ratio * q_shape.w,
                            q_shape.c));
  }

  // The score tensor [b, kv_heads, gqa_ratio * T, keys] grows with the full
  // cache size. Above the chunk budget of the backend
  // (`DecomposedSdpaScoreChunkBudget`), build the graph for chunks of whole
  // query heads of every GQA group, which a mask shared by the query heads
  // applies to unchanged, and concatenate their outputs. The score tensors of
  // the chunks are live one after the other, so the memory planner gives them
  // one chunk-sized buffer. The chunks are sized by the bytes live per score
  // element: the logits in the query data type, plus the probabilities on
  // plain K/V tensors. A mask per query head needs the logits of all heads
  // unfolded, so it keeps a single chunk.
  const int num_chunks =
      (mask_desc == nullptr ||
       MaskAppliesToFoldedLogits(mask.tensor_desc.GetBHWCShape(), q_shape))
          ? NumDecomposedSdpaScoreChunks(
                q_shape, k_shape,
                DecomposedSdpaScoreChunkBudget(
                    model_builder->gpu_info(), max_decomposed_score_bytes,
                    max_decomposed_score_chunk_bytes),
                DecomposedSdpaBytesPerScore(q.tensor_desc.GetDataType(),
                                            attr.from_cache_update))
          : 1;
  const int chunk_rows = gqa_ratio / num_chunks * q_shape.w;
  // The dequantization scales of quantized K/V caches, broadcast to one per
  // matmul output channel (the cache slots for Q*K^T and the head_dim elements
  // for P*V) and shared by all chunks. The matmuls output the query data type,
  // so both scales use it.
  ::ml_drift::GpuModelBuilder::TensorHandle scale_k;
  ::ml_drift::GpuModelBuilder::TensorHandle scale_v;
  if (quant_kv) {
    scale_k = model_builder->AddConstantTensor(
        BroadcastScale(*attr.scale_k, attr.bmm1_weights.weights_shape.o),
        q.tensor_desc.GetDataType());
    scale_v = model_builder->AddConstantTensor(
        BroadcastScale(*attr.scale_v, attr.bmm2_weights.weights_shape.o),
        q.tensor_desc.GetDataType());
  }
  std::vector<::ml_drift::GpuModelBuilder::TensorHandle> chunk_outputs;
  chunk_outputs.reserve(num_chunks);
  for (int chunk = 0; chunk < num_chunks; ++chunk) {
    const ::ml_drift::GpuModelBuilder::TensorHandle q_rows =
        num_chunks == 1
            ? q_for_bmm1
            : model_builder->SubTensor(
                  q_for_bmm1, ::ml_drift::BHWC(0, 0, chunk * chunk_rows, 0),
                  ::ml_drift::BHWC(q_shape.b, k_shape.h, chunk_rows,
                                   q_shape.c));
    ABSL_ASSIGN_OR_RETURN(
        auto chunk_output,
        BuildDecomposedSdpa(attr, q_shape, q_rows, k_for_bmm, v_for_bmm,
                            mask_desc != nullptr ? &mask : nullptr,
                            param_desc != nullptr ? &param_tensor : nullptr,
                            quant_kv ? &scale_k : nullptr,
                            quant_kv ? &scale_v : nullptr, model_builder));
    chunk_outputs.push_back(chunk_output);
  }
  ::ml_drift::GpuModelBuilder::TensorHandle output =
      num_chunks == 1
          ? chunk_outputs[0]
          : model_builder->Concat(chunk_outputs, ::ml_drift::Axis::kWidth);

  const auto output_shape = output_ref.tensor_desc.GetBHWCShape();
  if (output.tensor_desc.GetBHWCShape() != output_shape) {
    output = model_builder->Reshape(output, output_shape);
  }
  return UpdateOutputTensorWithCast(output, output_id, output_dtype,
                                    model_builder);
}

absl::Status CreateSdpaTransposedFromNode(
    const std::vector<::ml_drift::Value*>& inputs,
    const std::vector<::ml_drift::Value*>& outputs,
    const ::ml_drift::Node& node, ::ml_drift::GpuModelBuilder* model_builder,
    UnpackedInt4KvCache* unpacked_int4_kv_cache) {
  const SdpaTransposedAttributes& attr =
      std::any_cast<const SdpaTransposedAttributes&>(node.operation.attributes);
  std::vector<uint32_t> input_ids;
  input_ids.reserve(inputs.size());
  for (const auto* input : inputs) input_ids.push_back(input->id);
  return BuildSdpaTransposedGpuGraph(
      input_ids, outputs[0]->id, attr, model_builder,
      kMaxDecomposedSdpaScoreBytes, kMaxDecomposedSdpaScoreChunkBytes,
      unpacked_int4_kv_cache);
}

absl::Status CreateSdpaTransposedFromIrOp(
    const std::vector<const ::ml_drift::ir::IrTensor*>& inputs,
    const std::vector<const ::ml_drift::ir::IrTensor*>& outputs,
    const ::ml_drift::ir::IrOp& node,
    ::ml_drift::GpuModelBuilder* model_builder,
    UnpackedInt4KvCache* unpacked_int4_kv_cache) {
  const SdpaTransposedAttributes& attr =
      std::any_cast<const SdpaTransposedAttributes&>(node.attr);
  std::vector<uint32_t> input_ids;
  input_ids.reserve(inputs.size());
  for (const auto* input : inputs) input_ids.push_back(input->id);
  return BuildSdpaTransposedGpuGraph(
      input_ids, outputs[0]->id, attr, model_builder,
      kMaxDecomposedSdpaScoreBytes, kMaxDecomposedSdpaScoreChunkBytes,
      unpacked_int4_kv_cache);
}

}  // namespace litert::ml_drift
