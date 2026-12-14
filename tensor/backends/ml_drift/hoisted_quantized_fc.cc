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

#include "tensor/backends/ml_drift/hoisted_quantized_fc.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_replace.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/kernel_info.h"  // from @ml_drift
#include "ml_drift/common/kernels/fully_connected_util.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/compiler_options.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/tuning_type.h"  // from @ml_drift
#include "ml_drift/common/task/weights_layout.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "ml_drift/common/util.h"  // from @ml_drift

namespace litert::tensor {
namespace ml_drift = ::ml_drift;
namespace {

int NextPowerOfTwo(int v) {
  int p = 1;
  while (p < v && p < 1024) p *= 2;
  return p;
}

bool IsDesktopOpenClGpu(const ml_drift::GpuInfo& gpu_info) {
  if (!gpu_info.IsApiOpenCl()) return false;
  if (gpu_info.IsAMD() && gpu_info.amd_info.IsXclipse()) return false;
  return gpu_info.IsNvidia() || gpu_info.IsAMD() || gpu_info.IsIntel();
}

bool OpenClHoistedFcEnabled(const ml_drift::GpuInfo& gpu_info,
                            const ml_drift::WeightsDescription& weights_desc,
                            ml_drift::DataType src_dtype, int total_spatial,
                            int dst_slices) {
  if (!gpu_info.IsApiOpenCl()) return false;
  if (total_spatial < 1 || total_spatial > 8) return false;
  if (src_dtype != ml_drift::DataType::kFloat16 &&
      src_dtype != ml_drift::DataType::kFloat32) {
    return false;
  }
  if (const char* env = std::getenv("LRT_OPENCL_HOISTED_FC");
      env != nullptr && env[0] != '\0') {
    const absl::string_view sv(env);
    if (sv == "0" || sv == "false") return false;
    if (sv == "1" || sv == "true") return true;
  }
  // On desktop OpenCL GPUs (NVIDIA / AMD / Intel), linear `I4O4` quantized
  // small-batch speculative verify (`W=2..8`) and narrow `W=1` projections
  // (`dst_slices <= 128`) benefit substantially from single-tile multi-token
  // weight reuse, streaming column unpack, and batched tree reduction. Wide
  // `W=1` decode stays on ML Drift's native `FullyConnected` unless
  // `LRT_OPENCL_HOISTED_FC=1`, and mobile Adreno/Mali keep ML Drift's FP16
  // inner loop by default unless `force_for_f32_scale` or
  // `LRT_OPENCL_HOISTED_FC=1`.
  return IsDesktopOpenClGpu(gpu_info) && weights_desc.IsLinearLayout() &&
         (total_spatial >= 2 || dst_slices <= 128);
}

int RangeShiftForStorageType(ml_drift::DataType storage_type) {
  if (storage_type == ml_drift::DataType::kUint8) return 128;
  if (storage_type == ml_drift::DataType::kUint4) return 8;
  if (storage_type == ml_drift::DataType::kUint2) return 2;
  return 0;
}

bool IsLargeDesktopGpu(const ml_drift::GpuInfo& gpu_info) {
  if ((gpu_info.IsAMD() && !gpu_info.amd_info.IsXclipse()) ||
      gpu_info.IsNvidia() || gpu_info.IsIntel()) {
    return gpu_info.GetComputeUnitsCount() >= 8;
  }
  if (gpu_info.GetComputeUnitsCount() < 32) return false;
  return gpu_info.IsApple() ||
         (!gpu_info.IsAdreno() && !gpu_info.IsMali() && !gpu_info.IsPowerVR() &&
          gpu_info.IsApiOpenCl());
}

int SelectWorkGroupSizeXTarget(int dst_slices, int cu_count) {
  if (dst_slices >= 8192) return 64;
  // Prefer `x = 16` for wide projections (`dst_slices >= 1024`) so workgroup
  // counts stay large enough to avoid tail-wave stalls on 16-SM+ GPUs (e.g.,
  // `3104 / 16 = 194` WGs vs `3104 / 32 = 97 = 6*16 + 1`), while still
  // coalescing 128B (`kUint4`) / 256B (`kUint8`) weight loads per half-warp.
  if (dst_slices >= 1024) return 16;
  return dst_slices < cu_count * 8 ? 2 : 8;
}

ml_drift::int3 SelectWorkGroupSize(const ml_drift::GpuInfo& gpu_info,
                                   ml_drift::DataType weights_type,
                                   int dst_slices, int max_y_size,
                                   int total_spatial, int spatial_tiles) {
  int wg_total_size = 128;
  if (gpu_info.IsAdreno()) {
    wg_total_size = gpu_info.adreno_info.generation >=
                            ml_drift::AdrenoInfo::Generation::kGen7
                        ? 256
                        : 128;
    if (gpu_info.adreno_info.IsLowEnd()) {
      wg_total_size = 32;
    }
  } else if (IsLargeDesktopGpu(gpu_info)) {
    wg_total_size = 256;
  }

  // Desktop OpenCL single-tile decode (`W=1`) and small-batch verify
  // (`W=2..5`): keep `x = 16` on wide layers to avoid tail-wave stalls and
  // preserve coalescing, use `(64, 2, 1)` on huge vocab heads
  // (`dst_slices >= 8192`), and scale `y` on narrow projections
  // (`dst_slices = 65..512`) so all SMs stay saturated.
  if (IsDesktopOpenClGpu(gpu_info) && spatial_tiles == 1) {
    const int cu_count = std::max(1, gpu_info.GetComputeUnitsCount());
    const int max_y_pow2 = NextPowerOfTwo(std::max(1, max_y_size));
    if (dst_slices >= 8192) {
      return ml_drift::int3(64, 2, 1);
    }
    const int wg_cap = 128;
    const int preferred_x = SelectWorkGroupSizeXTarget(dst_slices, cu_count);
    const int min_x = dst_slices < cu_count * 8 ? 2 : 4;
    const int target_wgs = std::max(32, cu_count * 4);
    int x_size = preferred_x;
    while (x_size > min_x &&
           ml_drift::DivideRoundUp(dst_slices, x_size) < target_wgs) {
      x_size /= 2;
    }
    while (x_size > 1 && x_size > dst_slices) {
      x_size /= 2;
    }
    int y_size = std::min({max_y_pow2, wg_cap / x_size, 64});
    y_size = std::max(1, y_size);
    while (x_size * y_size < 32 && x_size * 2 <= dst_slices &&
           x_size * 2 * y_size <= wg_cap) {
      x_size *= 2;
    }
    return ml_drift::int3(x_size, y_size, 1);
  }

  if (total_spatial == 1) {
    int y_size = weights_type == ml_drift::DataType::kInt2 ? 32 : 16;
    if (dst_slices >= 512) {
      y_size = weights_type == ml_drift::DataType::kInt8 ? 8 : 16;
    }
    if (dst_slices >= 768) y_size = 8;
    if (dst_slices >= 1024) y_size = 4;
    if (dst_slices >= 1024 * 2 && weights_type == ml_drift::DataType::kInt8) {
      y_size = 2;
    }
    if (dst_slices >= 1024 * 4 && weights_type != ml_drift::DataType::kInt2) {
      y_size = std::min(2, y_size);
    }
    if (dst_slices >= 1024 * 8) y_size = 1;
    y_size = std::min(y_size, wg_total_size);
    int x_size = std::max(1, wg_total_size / y_size);
    if (dst_slices <= 64 && x_size >= 8) {
      x_size /= 2;
      y_size *= 2;
    }
    const int cu_count = std::max(1, gpu_info.GetComputeUnitsCount());
    while (y_size > max_y_size && y_size > 1 && x_size < dst_slices) {
      y_size /= 2;
      x_size *= 2;
    }
    while (y_size > max_y_size && y_size > 1) {
      y_size /= 2;
    }
    while ((x_size > dst_slices ||
            (dst_slices / x_size < cu_count && y_size * 2 <= max_y_size)) &&
           x_size > 1 && y_size * 2 <= wg_total_size) {
      x_size /= 2;
      y_size *= 2;
    }
    return ml_drift::int3(x_size, y_size, 1);
  }

  constexpr int kMaxTiledYSize = 16;
  const int y_limit =
      std::max(1, std::min({max_y_size, kMaxTiledYSize, wg_total_size}));
  const int target_threads =
      std::max(1, gpu_info.GetComputeUnitsCount()) * 1024;
  const int independent_tasks = dst_slices * spatial_tiles;
  int y_size = 1;
  while (independent_tasks * y_size < target_threads && y_size * 2 <= y_limit) {
    y_size *= 2;
  }
  int x_size = std::max(1, std::min(64, wg_total_size / y_size));
  while (x_size > 8 && x_size / 2 >= dst_slices) {
    x_size /= 2;
  }
  return ml_drift::int3(x_size, y_size, 1);
}

void AppendUnpackWeights(const ml_drift::WeightsDescription& weights_desc,
                         bool signed_int8_xor, absl::string_view dst_s_expr,
                         std::string* code) {
  if (weights_desc.type == ml_drift::DataType::kUint8) {
    if (weights_desc.IsLinearLayout()) {
      absl::StrAppend(code,
                      "      int linear_i4o4 = src_s * "
                      "args.dst_tensor.Slices() + ",
                      dst_s_expr, ";\n",
                      "      uint4 w = args.weights.Read(linear_i4o4);\n");
    } else {
      absl::StrAppend(code, "      uint4 w = args.weights.Read(", dst_s_expr,
                      ", src_s);\n");
    }
    if (signed_int8_xor) {
      absl::StrAppend(code,
                      "      w0 = ucl::Convert<float4>("
                      "ucl::Reinterpret<uint, char4>(w.x ^ 0x80808080u));\n",
                      "      w1 = ucl::Convert<float4>("
                      "ucl::Reinterpret<uint, char4>(w.y ^ 0x80808080u));\n",
                      "      w2 = ucl::Convert<float4>("
                      "ucl::Reinterpret<uint, char4>(w.z ^ 0x80808080u));\n",
                      "      w3 = ucl::Convert<float4>("
                      "ucl::Reinterpret<uint, char4>(w.w ^ 0x80808080u));\n");
    } else {
      absl::StrAppend(code,
                      "      ucl::U32x4ToU8x16AsVec4x4<float>(w, w0, w1, w2, "
                      "w3);\n");
    }
    return;
  }
  if (weights_desc.type == ml_drift::DataType::kUint4) {
    if (weights_desc.IsLinearLayout()) {
      absl::StrAppend(code,
                      "      int linear_i4o4 = src_s * "
                      "args.dst_tensor.Slices() + ",
                      dst_s_expr, ";\n",
                      "      uint2 w = args.weights.Read(linear_i4o4);\n",
                      "      ucl::U32x2ToU4x16AsVec4x4<float>(w, w0, w1, w2, "
                      "w3);\n");
    } else {
      absl::StrAppend(code, "      ushort4 w = args.weights.Read(", dst_s_expr,
                      ", src_s);\n",
                      "      ucl::U16x4ToU4x16AsVec4x4<float>(w, w0, w1, w2, "
                      "w3);\n");
    }
    return;
  }
  // `kUint2`
  if (weights_desc.IsLinearLayout()) {
    absl::StrAppend(code,
                    "      int linear_i4o4 = src_s * args.dst_tensor.Slices() "
                    "+ ",
                    dst_s_expr, ";\n",
                    "      uint w = args.weights.Read(linear_i4o4);\n",
                    "      ucl::U32x1ToU2x16AsVec4x4<float>(w, w0, w1, w2, "
                    "w3);\n");
  } else {
    absl::StrAppend(code, "      uchar4 w = args.weights.Read(", dst_s_expr,
                    ", src_s);\n",
                    "      ucl::U8x4ToU2x16AsVec4x4<float>(w, w0, w1, w2, "
                    "w3);\n");
  }
}

void AppendApplyHoistedScaleBias(
    const ml_drift::OHWI& scale_zp_shape, ml_drift::DataType weights_type,
    int effective_range_shift, bool is_block_quantized, bool has_zero_point,
    int tile_w, absl::string_view acc_prefix, absl::string_view xsum_prefix,
    absl::string_view dst_prefix, absl::string_view assign_op, bool use_fma,
    std::string* code) {
  const bool needs_bias = effective_range_shift != 0 || has_zero_point;
  if (is_block_quantized) {
    absl::StrAppend(code,
                    "    float4 w_scale = args.weights_scale.Read<float>("
                    "dst_s, 0, src_group_id);\n");
  } else if (ml_drift::fc::IsLinearQuantized(weights_type, scale_zp_shape)) {
    absl::StrAppend(
        code, "    float4 w_scale = args.weights_scale.Read<float>(dst_s);\n");
  } else {
    absl::StrAppend(code,
                    "    float4 w_scale = ucl::Init<float4>(args.scale);\n");
  }
  if (needs_bias) {
    if (has_zero_point) {
      if (is_block_quantized) {
        absl::StrAppend(code,
                        "    float4 w_zp = args.weights_zero_point.Read<float>("
                        "dst_s, 0, src_group_id);\n");
      } else if (ml_drift::fc::IsLinearQuantized(weights_type,
                                                 scale_zp_shape)) {
        absl::StrAppend(
            code,
            "    float4 w_zp = args.weights_zero_point.Read<float>(dst_s);\n");
      } else {
        absl::StrAppend(
            code, "    float4 w_zp = ucl::Init<float4>(args.zero_point);\n");
      }
      if (effective_range_shift != 0) {
        absl::StrAppend(code,
                        "    float4 w_bias = -w_scale * ("
                        "ucl::Init<float4>(",
                        effective_range_shift, ".0f) + w_zp);\n");
      } else {
        absl::StrAppend(code, "    float4 w_bias = -w_scale * w_zp;\n");
      }
    } else {
      absl::StrAppend(code, "    float4 w_bias = -w_scale * ucl::Init<float4>(",
                      effective_range_shift, ".0f);\n");
    }
    for (int i = 0; i < tile_w; ++i) {
      if (use_fma) {
        absl::StrAppend(code, "    ", dst_prefix, i, " ", assign_op, " fma(",
                        acc_prefix, i, ", w_scale, ucl::Init<float4>(",
                        xsum_prefix, i, ") * w_bias);\n");
      } else {
        absl::StrAppend(code, "    ", dst_prefix, i, " ", assign_op, " ",
                        acc_prefix, i, " * w_scale + ", xsum_prefix, i,
                        " * w_bias;\n");
      }
    }
  } else {
    for (int i = 0; i < tile_w; ++i) {
      absl::StrAppend(code, "    ", dst_prefix, i, " ", assign_op, " ",
                      acc_prefix, i, " * w_scale;\n");
    }
  }
}

class HoistedQuantizedFullyConnected : public ml_drift::GPUOperation {
 public:
  HoistedQuantizedFullyConnected() = default;
  HoistedQuantizedFullyConnected(HoistedQuantizedFullyConnected&&) = default;
  HoistedQuantizedFullyConnected& operator=(HoistedQuantizedFullyConnected&&) =
      default;
  HoistedQuantizedFullyConnected(const HoistedQuantizedFullyConnected&) =
      delete;
  HoistedQuantizedFullyConnected& operator=(
      const HoistedQuantizedFullyConnected&) = delete;

  std::vector<ml_drift::int3> GetPossibleKernelWorkGroups(
      ml_drift::TuningType tuning_type, const ml_drift::GpuInfo& gpu_info,
      const ml_drift::KernelInfo& kernel_info) const override {
    return {work_group_size_};
  }

  ml_drift::int3 GetGridSize() const override {
    const int total_spatial =
        dst_[0]->Batch() * dst_[0]->Height() * dst_[0]->Width();
    const int spatial_tiles = ml_drift::DivideRoundUp(total_spatial, tile_w_);
    return ml_drift::int3(dst_[0]->Slices(), work_group_size_.y * spatial_tiles,
                          1);
  }

  static std::unique_ptr<HoistedQuantizedFullyConnected> Create(
      const ml_drift::GpuInfo& gpu_info, const ml_drift::TensorDescriptor& src,
      const ml_drift::TensorDescriptor& dst,
      const ml_drift::ExternalWeights& weights,
      const ml_drift::TensorDescriptor* bias, const ml_drift::BHWC& dst_shape,
      bool force_for_f32_scale) {
    auto op = std::make_unique<HoistedQuantizedFullyConnected>();
    const ml_drift::WeightsDescription& weights_desc = weights.desc;
    const ml_drift::OHWI& weights_shape = weights.shape;
    const ml_drift::DataType weights_type =
        ml_drift::fc::GetDataTypeForWeights(weights_desc.type);
    const ml_drift::OHWI scale_zp_shape =
        weights.scale ? weights.scale_zp_shape : ml_drift::OHWI(1, 1, 1, 1);
    const bool has_bias = bias != nullptr;
    const bool has_zero_point =
        weights.zero_point != nullptr || weights.scalar_zero_point.has_value();

    const int total_spatial = dst_shape.b * dst_shape.h * dst_shape.w;
    const int tile_w = total_spatial == 1 ? 1 : std::min(8, total_spatial);
    op->tile_w_ = tile_w;

    op->AddSrcTensor("src_tensor", src);
    op->AddDstTensor("dst_tensor", dst);
    const int dst_slices = ml_drift::DivideRoundUp(weights_shape.o, 4);
    const int src_slices = ml_drift::DivideRoundUp(weights_shape.i, 4);
    int src_group_size = 0;
    if (scale_zp_shape.i != 1) {
      const int src_groups = scale_zp_shape.i;
      src_group_size = src_slices / src_groups;
      op->args_.AddInt("src_groups", src_groups);
      op->args_.AddInt("src_group_size", src_group_size);
    }

    const int spatial_tiles = ml_drift::DivideRoundUp(total_spatial, tile_w);
    const int max_y_size =
        scale_zp_shape.i != 1 ? scale_zp_shape.i : src_slices;
    op->work_group_size_ =
        SelectWorkGroupSize(gpu_info, weights_type, dst_slices, max_y_size,
                            total_spatial, spatial_tiles);
    const bool wg_reduction = op->work_group_size_.y != 1;
    const bool spatial_major = spatial_tiles > 1;
    op->work_group_launch_order_ =
        spatial_major ? ml_drift::int3(1, 0, 2) : ml_drift::int3(0, 1, 2);

    op->code_ = GenerateKernelCode(
        src, dst_shape, gpu_info, weights_desc, weights_type, scale_zp_shape,
        src_group_size, has_bias, has_zero_point, tile_w, spatial_tiles == 1,
        wg_reduction, spatial_major, op->work_group_size_);
    // Keep `-cl-fast-relaxed-math` off for FP16-subnormal FP32-promoted scales
    // (`force_for_f32_scale`) so subnormal scales are never flushed to zero.
    if (!force_for_f32_scale && IsDesktopOpenClGpu(gpu_info)) {
      op->compiler_options_.push_back(
          ml_drift::CompilerOptions::kClFastRelaxedMath);
    }
    ml_drift::fc::AddWeightsArguments(weights, /*vec_size=*/16, op.get());
    if (bias != nullptr) {
      op->AddSrcTensor("biases", *bias);
    }
    op->flops_ = static_cast<uint64_t>(dst_shape.b) * dst_shape.h *
                 dst_shape.w * dst_shape.c * weights_shape.i * 2ULL;
    return op;
  }

 private:
  static std::string GenerateKernelCode(
      const ml_drift::TensorDescriptor& src, const ml_drift::BHWC& dst_shape,
      const ml_drift::GpuInfo& gpu_info,
      const ml_drift::WeightsDescription& weights_desc,
      ml_drift::DataType weights_type, const ml_drift::OHWI& scale_zp_shape,
      int src_group_size, bool has_bias, bool has_zero_point, int tile_w,
      bool single_spatial_tile, bool wg_reduction, bool spatial_major,
      const ml_drift::int3& work_group_size) {
    const int total_spatial = dst_shape.b * dst_shape.h * dst_shape.w;
    const bool w_only = (dst_shape.b == 1 && dst_shape.h == 1);
    const bool single_token = (total_spatial == 1);
    const bool is_block_quantized =
        ml_drift::fc::IsBlockQuantized(weights_type, scale_zp_shape);
    const bool signed_int8_xor =
        weights_desc.type == ml_drift::DataType::kUint8 &&
        (gpu_info.IsApiOpenCl() || gpu_info.IsApiMetal());
    // On desktop OpenCL linear `kUint4` multi-token tiles (`tile_w >= 2`),
    // stream one 4-element column at a time instead of materializing all 16
    // floats (`w0..w3`) simultaneously, cutting live weight registers from 16
    // to 4 while retaining native nibble extract.
    const bool stream_int4 = IsDesktopOpenClGpu(gpu_info) && tile_w >= 2 &&
                             weights_desc.IsLinearLayout() &&
                             weights_desc.type == ml_drift::DataType::kUint4;
    const int effective_range_shift =
        signed_int8_xor ? 0 : RangeShiftForStorageType(weights_desc.type);
    const bool direct_block_dequant =
        is_block_quantized && (tile_w >= 2 || IsDesktopOpenClGpu(gpu_info));
    const bool track_x_sum =
        !direct_block_dequant && (effective_range_shift != 0 || has_zero_point);
    const bool use_fma = ml_drift::fc::UseFMA(gpu_info);

    std::string c;
    c += "MAIN_FUNCTION($0) {\n";
    if (spatial_major) {
      c += "  int sp_tile = ucl::GetGroupId<0>();\n";
      c += "  int dst_group = ucl::GetGroupId<1>();\n";
    } else {
      c += "  int dst_group = ucl::GetGroupId<0>();\n";
      c += "  int sp_tile = ucl::GetGroupId<1>();\n";
    }
    c += "  int dst_s = dst_group * WG_SIZE_X + ucl::GetLocalId<0>();\n";
    c += "  int dst_end_slice = args.dst_tensor.Slices();\n";
    if (wg_reduction) {
      c += "  int dst_s_wg_offset = dst_group * WG_SIZE_X;\n";
      c += "  if (dst_s_wg_offset >= dst_end_slice) return;\n";
    } else {
      c += "  if (dst_s >= dst_end_slice) return;\n";
    }
    if (!single_token && !single_spatial_tile) {
      absl::StrAppend(&c, "  int sp_base = sp_tile * ", tile_w, ";\n");
      if (w_only) {
        c += "  int total_sp = args.dst_tensor.Width();\n";
      } else {
        absl::StrAppend(&c, "  int total_sp = ", total_spatial, ";\n");
      }
      c += "  if (sp_base >= total_sp) return;\n";
    }

    for (int sp_id = 0; sp_id < tile_w; ++sp_id) {
      absl::StrAppend(&c, "  float4 r_sp", sp_id,
                      " = ucl::Init<float4>(0.0f);\n");
    }
    if (wg_reduction) {
      c += "  int2 tid;\n";
      c += "  tid.x = ucl::GetLocalId<0>();\n";
      c += "  tid.y = ucl::GetLocalId<1>();\n";
      c += "  if (dst_s < dst_end_slice) {\n";
    }

    auto emit_step_body = [&](absl::string_view acc_prefix,
                              absl::string_view xsum_prefix,
                              bool apply_block_sb) {
      for (int i = 0; i < tile_w; ++i) {
        const std::string val_name = absl::StrCat("v", i);
        if (single_token) {
          absl::StrAppend(&c, "    float4 ", val_name,
                          " = args.src_tensor.Read<float>(0, 0, src_s, 0);\n");
        } else if (w_only && single_spatial_tile) {
          absl::StrAppend(&c, "    float4 ", val_name,
                          " = args.src_tensor.Read<float>(", i,
                          ", 0, src_s, 0);\n");
        } else if (w_only) {
          std::string x_coord = absl::StrCat("sp_base + ", i);
          if (!src.CanReadOutOfBorder(ml_drift::Axis::kWidth, gpu_info)) {
            x_coord = absl::StrCat("min(", x_coord, ", total_sp - 1)");
          }
          absl::StrAppend(&c, "    float4 ", val_name,
                          " = args.src_tensor.Read<float>(", x_coord,
                          ", 0, src_s, 0);\n");
        } else {
          const std::string sp_expr =
              single_spatial_tile
                  ? std::to_string(i)
                  : absl::StrCat("min(sp_base + ", i, ", total_sp - 1)");
          absl::StrAppend(&c, "    int sp_idx", i, " = ", sp_expr, ";\n");
          absl::StrAppend(&c, "    int b_c", i, " = sp_idx", i, " % ",
                          dst_shape.b, ";\n");
          absl::StrAppend(&c, "    int x_c", i, " = (sp_idx", i, " / ",
                          dst_shape.b, ") % ", dst_shape.w, ";\n");
          absl::StrAppend(&c, "    int y_c", i, " = sp_idx", i, " / ",
                          dst_shape.b * dst_shape.w, ";\n");
          absl::StrAppend(&c, "    float4 ", val_name,
                          " = args.src_tensor.Read<float>(x_c", i, ", y_c", i,
                          ", src_s, b_c", i, ");\n");
        }
        if (track_x_sum) {
          absl::StrAppend(&c, "    ", xsum_prefix, i, " += (", val_name,
                          ".x + ", val_name, ".y) + (", val_name, ".z + ",
                          val_name, ".w);\n");
        }
      }

      const bool needs_block_bias =
          apply_block_sb && (effective_range_shift != 0 || has_zero_point);
      auto emit_scale_and_fma = [&](absl::string_view w_var,
                                    absl::string_view v_comp) {
        if (apply_block_sb) {
          if (needs_block_bias) {
            if (use_fma) {
              absl::StrAppend(&c, "    ", w_var, " = fma(", w_var,
                              ", blk_scale, blk_bias);\n");
            } else {
              absl::StrAppend(&c, "    ", w_var, " = ", w_var,
                              " * blk_scale + blk_bias;\n");
            }
          } else {
            absl::StrAppend(&c, "    ", w_var, " *= blk_scale;\n");
          }
        }
        for (int i = 0; i < tile_w; ++i) {
          if (use_fma) {
            absl::StrAppend(&c, "    ", acc_prefix, i,
                            " = fma(ucl::Init<float4>(v", i, ".", v_comp, "), ",
                            w_var, ", ", acc_prefix, i, ");\n");
          } else {
            absl::StrAppend(&c, "    ", acc_prefix, i, " += v", i, ".", v_comp,
                            " * ", w_var, ";\n");
          }
        }
      };

      if (weights_desc.IsLinearLayout() &&
          weights_desc.type == ml_drift::DataType::kUint8 && signed_int8_xor) {
        c +=
            "    int linear_i4o4 = src_s * args.dst_tensor.Slices() + dst_s;\n";
        c += "    uint4 w = args.weights.Read(linear_i4o4);\n";
        static constexpr const char* kComps[4] = {"x", "y", "z", "w"};
        for (int k = 0; k < 4; ++k) {
          absl::StrAppend(&c, "    float4 wk", k,
                          " = ucl::Convert<float4>(ucl::Reinterpret<uint, "
                          "char4>(w.",
                          kComps[k], " ^ 0x80808080u));\n");
          emit_scale_and_fma(absl::StrCat("wk", k), kComps[k]);
        }
      } else if (stream_int4) {
        c +=
            "    int linear_i4o4 = src_s * args.dst_tensor.Slices() + dst_s;\n";
        c += "    uint2 w = args.weights.Read(linear_i4o4);\n";
        struct NibbleSlice {
          const char* lane;
          int base_shift;
          const char* v_comp;
        };
        static constexpr NibbleSlice kSlices[4] = {
            {"x", 0, "x"},
            {"x", 16, "y"},
            {"y", 0, "z"},
            {"y", 16, "w"},
        };
        for (int k = 0; k < 4; ++k) {
          const auto& s = kSlices[k];
          absl::StrAppend(&c, "    float4 wk", k, ";\n");
          absl::StrAppend(&c, "    wk", k, ".x = ucl::Convert<float>((w.",
                          s.lane, s.base_shift ? " >> 16u" : "", ") & 15u);\n");
          absl::StrAppend(&c, "    wk", k, ".y = ucl::Convert<float>((w.",
                          s.lane, " >> ", s.base_shift + 4, "u) & 15u);\n");
          absl::StrAppend(&c, "    wk", k, ".z = ucl::Convert<float>((w.",
                          s.lane, " >> ", s.base_shift + 8, "u) & 15u);\n");
          absl::StrAppend(&c, "    wk", k, ".w = ucl::Convert<float>((w.",
                          s.lane, " >> ", s.base_shift + 12, "u) & 15u);\n");
          emit_scale_and_fma(absl::StrCat("wk", k), s.v_comp);
        }
      } else {
        c += "    float4 w0, w1, w2, w3;\n";
        AppendUnpackWeights(weights_desc, signed_int8_xor, "dst_s", &c);
        emit_scale_and_fma("w0", "x");
        emit_scale_and_fma("w1", "y");
        emit_scale_and_fma("w2", "z");
        emit_scale_and_fma("w3", "w");
      }
    };

    const std::string start_slice = wg_reduction ? "tid.y" : "0";
    const std::string slice_stride = wg_reduction ? "WG_SIZE_Y" : "1";
    const bool use_unroll_hint = IsDesktopOpenClGpu(gpu_info) && tile_w >= 2;
    if (is_block_quantized) {
      absl::StrAppend(&c, "  for (int src_group_id = ", start_slice,
                      "; src_group_id < args.src_groups; src_group_id += ",
                      slice_stride, ") {\n");
      if (direct_block_dequant) {
        c += "    float4 blk_scale = args.weights_scale.Read<float>("
             "dst_s, 0, src_group_id);\n";
        if (effective_range_shift != 0 || has_zero_point) {
          if (has_zero_point) {
            c += "    float4 blk_zp = args.weights_zero_point.Read<float>("
                 "dst_s, 0, src_group_id);\n";
            if (effective_range_shift != 0) {
              absl::StrAppend(&c,
                              "    float4 blk_bias = -blk_scale * ("
                              "ucl::Init<float4>(",
                              effective_range_shift, ".0f) + blk_zp);\n");
            } else {
              c += "    float4 blk_bias = -blk_scale * blk_zp;\n";
            }
          } else {
            absl::StrAppend(&c,
                            "    float4 blk_bias = -blk_scale * "
                            "ucl::Init<float4>(",
                            effective_range_shift, ".0f);\n");
          }
        }
        const std::string group_bound = src_group_size > 0
                                            ? std::to_string(src_group_size)
                                            : "args.src_group_size";
        if (use_unroll_hint) {
          c += "    #pragma unroll 2\n";
        }
        absl::StrAppend(&c, "    for (int src_sub_id = 0; src_sub_id < ",
                        group_bound, "; src_sub_id += 1) {\n");
        absl::StrAppend(&c, "      int src_s = src_group_id * ", group_bound,
                        " + src_sub_id;\n");
        emit_step_body("r_sp", "", /*apply_block_sb=*/true);
        c += "    }\n";
      } else {
        for (int i = 0; i < tile_w; ++i) {
          absl::StrAppend(&c, "    float4 b_acc", i,
                          " = ucl::Init<float4>(0.0f);\n");
        }
        if (track_x_sum) {
          for (int i = 0; i < tile_w; ++i) {
            absl::StrAppend(&c, "    float b_xsum", i, " = 0.0f;\n");
          }
        }
        c += "    for (int src_sub_id = 0; src_sub_id < args.src_group_size; "
             "src_sub_id += 1) {\n";
        c += "      int src_s = src_group_id * args.src_group_size + "
             "src_sub_id;\n";
        emit_step_body("b_acc", "b_xsum", /*apply_block_sb=*/false);
        c += "    }\n";
        AppendApplyHoistedScaleBias(
            scale_zp_shape, weights_type, effective_range_shift,
            /*is_block_quantized=*/true, has_zero_point, tile_w, "b_acc",
            "b_xsum", "r_sp", "+=", use_fma, &c);
      }
      c += "  }\n";
    } else {
      for (int i = 0; i < tile_w; ++i) {
        absl::StrAppend(&c, "  float4 acc", i, " = ucl::Init<float4>(0.0f);\n");
      }
      if (track_x_sum) {
        for (int i = 0; i < tile_w; ++i) {
          absl::StrAppend(&c, "  float xsum", i, " = 0.0f;\n");
        }
      }
      if (use_unroll_hint) {
        c += "  #pragma unroll 2\n";
      }
      absl::StrAppend(&c, "  for (int src_s = ", start_slice,
                      "; src_s < args.src_tensor.Slices(); src_s += ",
                      slice_stride, ") {\n");
      emit_step_body("acc", "xsum", /*apply_block_sb=*/false);
      c += "  }\n";
      AppendApplyHoistedScaleBias(
          scale_zp_shape, weights_type, effective_range_shift,
          /*is_block_quantized=*/false, has_zero_point, tile_w, "acc", "xsum",
          "r_sp", "=", use_fma, &c);
    }

    if (wg_reduction) {
      c += "  }\n";
      const int wg_threads = work_group_size.x * work_group_size.y;
      const size_t max_local_bytes =
          IsDesktopOpenClGpu(gpu_info) ? 24576u : 16384u;
      const bool single_barrier_all =
          work_group_size.y <= 8 &&
          static_cast<size_t>(tile_w) * wg_threads * 16 <= max_local_bytes;
      const bool batched_tree_all =
          !single_barrier_all &&
          static_cast<size_t>(tile_w) * wg_threads * 16 <= max_local_bytes;
      if (single_barrier_all) {
        absl::StrAppend(&c, "  __local float4 temp[", tile_w, "][", wg_threads,
                        "];\n");
        c += "  int red_idx = tid.y * WG_SIZE_X + tid.x;\n";
        for (int sp_id = 0; sp_id < tile_w; ++sp_id) {
          absl::StrAppend(&c, "  temp[", sp_id, "][red_idx] = r_sp", sp_id,
                          ";\n");
        }
        c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
        c += "  if (dst_s >= dst_end_slice || tid.y != 0) return;\n";
        for (int sp_id = 0; sp_id < tile_w; ++sp_id) {
          c += "  for (int ry = 1; ry < WG_SIZE_Y; ++ry) {\n";
          absl::StrAppend(&c, "    r_sp", sp_id, " += temp[", sp_id,
                          "][ry * WG_SIZE_X + tid.x];\n");
          c += "  }\n";
        }
      } else if (batched_tree_all) {
        // Batched power-of-2 tree reduction across all `tile_w` slots in one
        // pass (`log2(WG_SIZE_Y)` barriers total instead of `tile_w`x).
        absl::StrAppend(&c, "  __local float4 temp[", tile_w, "][", wg_threads,
                        "];\n");
        c += "  int red_idx = tid.y * WG_SIZE_X + tid.x;\n";
        for (int sp_id = 0; sp_id < tile_w; ++sp_id) {
          absl::StrAppend(&c, "  temp[", sp_id, "][red_idx] = r_sp", sp_id,
                          ";\n");
        }
        c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
        for (int stride = work_group_size.y / 2; stride >= 1; stride /= 2) {
          absl::StrAppend(&c, "  if (tid.y < ", stride, ") {\n");
          for (int sp_id = 0; sp_id < tile_w; ++sp_id) {
            absl::StrAppend(&c, "    temp[", sp_id, "][red_idx] += temp[",
                            sp_id, "][(tid.y + ", stride,
                            ") * WG_SIZE_X + tid.x];\n");
          }
          c += "  }\n";
          if (stride > 1) {
            c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
          }
        }
        c += "  if (dst_s >= dst_end_slice || tid.y != 0) return;\n";
        for (int sp_id = 0; sp_id < tile_w; ++sp_id) {
          absl::StrAppend(&c, "  r_sp", sp_id, " = temp[", sp_id,
                          "][tid.x];\n");
        }
      } else {
        const int local_batch_size = ml_drift::fc::GetLocalBatchSize(
            gpu_info, ml_drift::CalculationsPrecision::kF32, tile_w,
            work_group_size);
        c += "  __local float4 temp";
        if (local_batch_size != 1) {
          absl::StrAppend(&c, "[", local_batch_size, "]");
        }
        absl::StrAppend(&c, "[", wg_threads, "];\n");

        const int upload_groups =
            ml_drift::DivideRoundUp(tile_w, local_batch_size);
        for (int group = 0; group < upload_groups; ++group) {
          const int first = group * local_batch_size;
          const int last = std::min(tile_w - 1, first + local_batch_size - 1);
          c += ml_drift::fc::GetReductionCode(first, last, local_batch_size,
                                              "tid.x", "tid.y", "WG_SIZE_Y",
                                              "temp");
          if (group != upload_groups - 1) {
            c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
          }
        }
        c += "  if (dst_s >= dst_end_slice) return;\n";
        c += "  if (tid.y != 0) return;\n";
      }
    }

    if (has_bias) {
      c += "  float4 bias_value = args.biases.Read<float>(dst_s);\n";
    }
    if (single_token) {
      if (has_bias) {
        c += "  r_sp0 += bias_value;\n";
      }
      c += "  args.dst_tensor::type res_value = "
           "ucl::Convert<args.dst_tensor::type>(r_sp0);\n";
      c += "  args.dst_tensor.Write(res_value, 0, 0, dst_s, 0);\n";
    } else {
      for (int sp_id = 0; sp_id < tile_w; ++sp_id) {
        const std::string sp_expr = single_spatial_tile
                                        ? std::to_string(sp_id)
                                        : absl::StrCat("sp_base + ", sp_id);
        if (!single_spatial_tile) {
          absl::StrAppend(&c, "  if (", sp_expr, " < total_sp) {\n");
        } else {
          c += "  {\n";
        }
        if (has_bias) {
          absl::StrAppend(&c, "    r_sp", sp_id, " += bias_value;\n");
        }
        absl::StrAppend(&c,
                        "    args.dst_tensor::type res_value = "
                        "ucl::Convert<args.dst_tensor::type>(r_sp",
                        sp_id, ");\n");
        if (w_only) {
          absl::StrAppend(&c, "    args.dst_tensor.Write(res_value, ", sp_expr,
                          ", 0, dst_s, 0);\n");
        } else {
          absl::StrAppend(&c, "    int sp_idx = ", sp_expr, ";\n");
          absl::StrAppend(&c, "    int b_c = sp_idx % ", dst_shape.b, ";\n");
          absl::StrAppend(&c, "    int x_c = (sp_idx / ", dst_shape.b, ") % ",
                          dst_shape.w, ";\n");
          absl::StrAppend(&c, "    int y_c = sp_idx / ",
                          dst_shape.b * dst_shape.w, ";\n");
          absl::StrAppend(&c,
                          "    args.dst_tensor.Write(res_value, x_c, y_c, "
                          "dst_s, b_c);\n");
        }
        c += "  }\n";
      }
    }
    c += "}\n";

    absl::StrReplaceAll({{"WG_SIZE_X", std::to_string(work_group_size.x)},
                         {"WG_SIZE_Y", std::to_string(work_group_size.y)}},
                        &c);
    return c;
  }

  int tile_w_ = 1;
};

}  // namespace

std::optional<ml_drift::GpuModelBuilder::TensorHandle>
TryAddHoistedQuantizedFullyConnected(
    ml_drift::GpuModelBuilder* builder,
    const ml_drift::GpuModelBuilder::TensorHandle& src,
    const ml_drift::GpuModelBuilder::Weights& weights,
    const ml_drift::GpuModelBuilder::TensorHandle* biases,
    absl::string_view op_name, bool force_for_f32_scale) {
  if (builder == nullptr) return std::nullopt;
  if (weights.shape.h != 1 || weights.shape.w != 1 || weights.shape.o <= 0 ||
      weights.shape.i <= 0) {
    return std::nullopt;
  }
  if (!weights.desc.IsI4O4()) return std::nullopt;
  if (weights.desc.type != ml_drift::DataType::kUint2 &&
      weights.desc.type != ml_drift::DataType::kUint4 &&
      weights.desc.type != ml_drift::DataType::kUint8) {
    return std::nullopt;
  }
  if (!weights.scale.has_value() || weights.scale_zp_shape.h != 1 ||
      weights.scale_zp_shape.w != 1 || weights.scale_zp_shape.o <= 1 ||
      weights.scale_zp_shape.i <= 0) {
    return std::nullopt;
  }
  const ml_drift::DataType src_dtype = src.tensor_desc.GetDataType();
  if (src_dtype != ml_drift::DataType::kFloat16 &&
      src_dtype != ml_drift::DataType::kFloat32) {
    return std::nullopt;
  }
  const ml_drift::BHWC src_shape = src.tensor_desc.GetBHWCShape();
  if (src_shape.b <= 0 || src_shape.h <= 0 || src_shape.w <= 0) {
    return std::nullopt;
  }
  const int total_spatial = src_shape.b * src_shape.h * src_shape.w;
  if (total_spatial <= 0) return std::nullopt;
  const int src_slices = ml_drift::DivideRoundUp(weights.shape.i, 4);
  if (weights.scale_zp_shape.i > 1 &&
      src_slices % weights.scale_zp_shape.i != 0) {
    return std::nullopt;
  }
  const int dst_slices = ml_drift::DivideRoundUp(weights.shape.o, 4);
  if (!force_for_f32_scale &&
      !OpenClHoistedFcEnabled(builder->gpu_info(), weights.desc, src_dtype,
                              total_spatial, dst_slices)) {
    return std::nullopt;
  }

  ml_drift::BHWC dst_shape = src_shape;
  dst_shape.c = weights.shape.o;
  ml_drift::GpuModelBuilder::TensorHandle dst =
      builder->AddTensor(dst_shape, src_dtype);

  ml_drift::ExternalWeights ext_weights;
  ext_weights.desc = weights.desc;
  ext_weights.shape = weights.shape;
  ext_weights.scale_zp_shape = weights.scale_zp_shape;
  ext_weights.scale = &weights.scale->tensor_desc;
  if (weights.zero_point.has_value()) {
    ext_weights.zero_point = &weights.zero_point->tensor_desc;
  }
  const ml_drift::TensorDescriptor* bias_desc =
      biases != nullptr ? &biases->tensor_desc : nullptr;

  auto fc_op = HoistedQuantizedFullyConnected::Create(
      builder->gpu_info(), src.tensor_desc, dst.tensor_desc, ext_weights,
      bias_desc, dst_shape, force_for_f32_scale);
  std::vector<ml_drift::GpuModelBuilder::ValueId> input_ids = {
      src.id, weights.weights.id, weights.scale->id};
  if (weights.zero_point.has_value()) {
    input_ids.push_back(weights.zero_point->id);
  }
  if (biases != nullptr) {
    input_ids.push_back(biases->id);
  }
  builder->AddGpuOperation(input_ids, {dst.id}, std::move(fc_op),
                           absl::StrCat(op_name, "_hoisted"));
  return dst;
}

}  // namespace litert::tensor
