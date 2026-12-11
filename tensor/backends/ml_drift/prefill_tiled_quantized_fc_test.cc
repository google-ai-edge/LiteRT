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

#include "tensor/backends/ml_drift/prefill_tiled_quantized_fc.h"

#include <cstdlib>
#include <optional>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/weights_layout.h"  // from @ml_drift
#include "ml_drift/common/util.h"  // from @ml_drift
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

namespace litert::tensor {
namespace {

using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::SizeIs;

class ScopedEnvVar {
 public:
  ScopedEnvVar(std::string name, std::optional<std::string> value)
      : name_(std::move(name)) {
    if (const char* old = std::getenv(name_.c_str()); old != nullptr) {
      old_value_ = std::string(old);
    }
    Set(value);
  }

  ~ScopedEnvVar() { Set(old_value_); }

  ScopedEnvVar(const ScopedEnvVar&) = delete;
  ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

 private:
  void Set(const std::optional<std::string>& val) {
#ifdef _WIN32
    _putenv_s(name_.c_str(), val.has_value() ? val->c_str() : "");
#else
    if (val.has_value()) {
      setenv(name_.c_str(), val->c_str(), /*overwrite=*/1);
    } else {
      unsetenv(name_.c_str());
    }
#endif
  }

  std::string name_;
  std::optional<std::string> old_value_;
};

ml_drift::GpuInfo MakeNvidiaOpenClGpuInfo() {
  ml_drift::GpuInfo info;
  ml_drift::GetGpuInfoFromDeviceDescription("NVIDIA H100 80GB HBM3",
                                            ml_drift::GpuApi::kOpenCl, &info);
  info.opencl_info.compute_units_count = 16;
  info.opencl_info.max_work_group_size_x = 1024;
  info.opencl_info.max_work_group_size_y = 1024;
  info.opencl_info.max_work_group_size_z = 64;
  info.opencl_info.max_work_group_total_size = 1024;
  return info;
}

ml_drift::GpuInfo MakeAppleMetalGpuInfo() {
  ml_drift::GpuInfo info;
  ml_drift::GetGpuInfoFromDeviceDescription("Apple M4 Max",
                                            ml_drift::GpuApi::kMetal, &info);
  info.metal_info.max_work_group_size_x = 1024;
  info.metal_info.max_work_group_size_y = 1024;
  info.metal_info.max_work_group_size_z = 1024;
  return info;
}

ml_drift::GpuInfo MakeAdrenoOpenClGpuInfo() {
  ml_drift::GpuInfo info;
  ml_drift::GetGpuInfoFromDeviceDescription("Adreno (TM) 750",
                                            ml_drift::GpuApi::kOpenCl, &info);
  info.opencl_info.compute_units_count = 8;
  info.opencl_info.max_work_group_size_x = 1024;
  info.opencl_info.max_work_group_size_y = 1024;
  info.opencl_info.max_work_group_size_z = 64;
  info.opencl_info.max_work_group_total_size = 1024;
  return info;
}

ml_drift::GpuInfo MakeWebGpuInfo() {
  ml_drift::GpuInfo info;
  ml_drift::GetGpuInfoFromDeviceDescription("NVIDIA RTX 4090",
                                            ml_drift::GpuApi::kWebGpu, &info);
  info.webgpu_info.max_compute_workgroup_size_x = 256;
  info.webgpu_info.max_compute_workgroup_size_y = 256;
  info.webgpu_info.max_compute_workgroup_size_z = 64;
  info.webgpu_info.max_compute_invocations_per_workgroup = 256;
  return info;
}

ml_drift::GpuModelBuilder::Weights MakeQuantizedWeights(
    ml_drift::GpuModelBuilder& builder, int out_channels, int in_channels,
    ml_drift::DataType storage_type, ml_drift::DataType scale_dtype,
    int block_size, bool has_zero_point, bool linear_layout) {
  ml_drift::GpuModelBuilder::Weights weights;
  weights.shape = ml_drift::OHWI(out_channels, 1, 1, in_channels);
  weights.desc.type = storage_type;
  weights.desc.layout =
      linear_layout ? ml_drift::WeightsLayout::kOSpatialIOGroupI4O4
                    : ml_drift::WeightsLayout::k2DYIsSpatialIOAndXIsOGroupI4O4;
  weights.desc.output_group_size = ml_drift::DivideRoundUp(out_channels, 4);

  const int num_groups =
      block_size > 0 ? ml_drift::DivideRoundUp(in_channels, block_size) : 1;
  weights.scale_zp_shape = ml_drift::OHWI(out_channels, 1, 1, num_groups);

  const ml_drift::DataType raw_tensor_dtype =
      storage_type == ml_drift::DataType::kUint8 ? ml_drift::DataType::kUint32
      : storage_type == ml_drift::DataType::kUint4
          ? (linear_layout ? ml_drift::DataType::kUint32
                           : ml_drift::DataType::kUint16)
          : (linear_layout ? ml_drift::DataType::kUint32
                           : ml_drift::DataType::kUint8);
  const int dst_slices = ml_drift::DivideRoundUp(out_channels, 4);
  const int src_slices = ml_drift::DivideRoundUp(in_channels, 4);
  if (linear_layout) {
    weights.weights = builder.AddTensor(
        ml_drift::BHWC(1, 1, src_slices, out_channels), raw_tensor_dtype);
  } else {
    ml_drift::TensorDescriptor tex_desc(raw_tensor_dtype,
                                        ml_drift::TensorStorageType::kTexture2D,
                                        ml_drift::Layout::kHW);
    tex_desc.SetBHWCShape(ml_drift::BHWC(1, src_slices, dst_slices, 4));
    weights.weights = builder.AddTensor(tex_desc);
  }
  const ml_drift::BHWC scale_shape =
      block_size > 0 ? ml_drift::BHWC(1, 1, dst_slices, num_groups * 4)
                     : ml_drift::BHWC(1, 1, 1, out_channels);
  weights.scale = builder.AddTensor(scale_shape, scale_dtype);
  if (has_zero_point) {
    weights.zero_point = builder.AddTensor(scale_shape, scale_dtype);
  }
  return weights;
}

TEST(PrefillTiledQuantizedFcTest, LowersOpenClBlockwiseInt4Prefill) {
  ScopedEnvVar env_enable("LRT_PREFILL_TILED_FC", std::nullopt);
  ScopedEnvVar env_tile("LRT_PREFILL_TILED_FC_TILE", std::nullopt);

  ml_drift::GpuModelBuilder builder(MakeNvidiaOpenClGpuInfo(), {},
                                    ml_drift::CalculationsPrecision::kF32,
                                    ml_drift::TensorStorageType::kBuffer);
  auto src = builder.AddTensor(ml_drift::BHWC(1, 1, 1024, 2048),
                               ml_drift::DataType::kFloat32);
  auto weights = MakeQuantizedWeights(
      builder, /*out_channels=*/4096, /*in_channels=*/2048,
      ml_drift::DataType::kUint4, ml_drift::DataType::kFloat32,
      /*block_size=*/32, /*has_zero_point=*/false, /*linear_layout=*/true);

  auto dst = TryAddPrefillTiledQuantizedFullyConnected(
      &builder, src, weights, /*biases=*/nullptr, "q_proj");
  ASSERT_TRUE(dst.has_value());
  EXPECT_EQ(dst->tensor_desc.GetBHWCShape(), ml_drift::BHWC(1, 1, 1024, 4096));

  ml_drift::GpuModel model;
  ASSERT_OK(builder.GetGpuModel({src.id, weights.weights.id, weights.scale->id},
                                {dst->id}, &model));
  ASSERT_THAT(model.nodes, SizeIs(1));
  EXPECT_EQ(model.nodes[0].name, "prefill_tiled_q_proj");
  EXPECT_EQ(model.nodes[0].gpu_operation->work_group_size_.x, 256);
  EXPECT_THAT(model.nodes[0].gpu_operation->code_,
              HasSubstr("a_smem[2][8][128]"));
  EXPECT_THAT(model.nodes[0].gpu_operation->code_,
              HasSubstr("b_smem[2][8][32]"));
  EXPECT_THAT(model.nodes[0].gpu_operation->code_, HasSubstr("uint2 w_init"));
  EXPECT_THAT(model.nodes[0].gpu_operation->code_, HasSubstr("& 15u"));
  EXPECT_THAT(model.nodes[0].gpu_operation->code_,
              Not(HasSubstr("weights_zero_point")));
}

TEST(PrefillTiledQuantizedFcTest, LowersPerChannelInt8XorSignExtension) {
  ScopedEnvVar env_enable("LRT_PREFILL_TILED_FC", std::nullopt);
  ScopedEnvVar env_tile("LRT_PREFILL_TILED_FC_TILE", std::nullopt);

  ml_drift::GpuModelBuilder builder(MakeNvidiaOpenClGpuInfo(), {},
                                    ml_drift::CalculationsPrecision::kF32,
                                    ml_drift::TensorStorageType::kBuffer);
  auto src = builder.AddTensor(ml_drift::BHWC(1, 1, 1024, 2048),
                               ml_drift::DataType::kFloat32);
  auto weights = MakeQuantizedWeights(
      builder, /*out_channels=*/2048, /*in_channels=*/2048,
      ml_drift::DataType::kUint8, ml_drift::DataType::kFloat32,
      /*block_size=*/0, /*has_zero_point=*/false, /*linear_layout=*/true);

  auto dst = TryAddPrefillTiledQuantizedFullyConnected(
      &builder, src, weights, /*biases=*/nullptr, "int8_pc");
  ASSERT_TRUE(dst.has_value());

  ml_drift::GpuModel model;
  ASSERT_OK(builder.GetGpuModel({src.id, weights.weights.id, weights.scale->id},
                                {dst->id}, &model));
  ASSERT_THAT(model.nodes, SizeIs(1));
  EXPECT_THAT(model.nodes[0].gpu_operation->code_, HasSubstr("^ 0x80808080u"));
  EXPECT_THAT(model.nodes[0].gpu_operation->code_, Not(HasSubstr("w_bias")));
}

TEST(PrefillTiledQuantizedFcTest, LowersBlockwiseInt2AndAffineInt4) {
  ScopedEnvVar env_enable("LRT_PREFILL_TILED_FC", std::nullopt);
  ScopedEnvVar env_tile("LRT_PREFILL_TILED_FC_TILE", std::nullopt);

  ml_drift::GpuModelBuilder builder(MakeNvidiaOpenClGpuInfo(), {},
                                    ml_drift::CalculationsPrecision::kF32,
                                    ml_drift::TensorStorageType::kBuffer);
  auto src = builder.AddTensor(ml_drift::BHWC(1, 1, 256, 512),
                               ml_drift::DataType::kFloat32);
  auto w_q2 = MakeQuantizedWeights(
      builder, /*out_channels=*/512, /*in_channels=*/512,
      ml_drift::DataType::kUint2, ml_drift::DataType::kFloat32,
      /*block_size=*/32, /*has_zero_point=*/false, /*linear_layout=*/true);
  auto dst_q2 = TryAddPrefillTiledQuantizedFullyConnected(
      &builder, src, w_q2, /*biases=*/nullptr, "q2");
  ASSERT_TRUE(dst_q2.has_value());

  auto w_q4_affine = MakeQuantizedWeights(
      builder, /*out_channels=*/512, /*in_channels=*/512,
      ml_drift::DataType::kUint4, ml_drift::DataType::kFloat32,
      /*block_size=*/32, /*has_zero_point=*/true, /*linear_layout=*/false);
  auto bias = builder.AddTensor(ml_drift::BHWC(1, 1, 1, 512),
                                ml_drift::DataType::kFloat32);
  auto dst_q4 = TryAddPrefillTiledQuantizedFullyConnected(
      &builder, src, w_q4_affine, &bias, "q4_affine");
  ASSERT_TRUE(dst_q4.has_value());

  ml_drift::GpuModel model;
  ASSERT_OK(builder.GetGpuModel(
      {src.id, w_q2.weights.id, w_q2.scale->id, w_q4_affine.weights.id,
       w_q4_affine.scale->id, w_q4_affine.zero_point->id, bias.id},
      {dst_q2->id, dst_q4->id}, &model));
  ASSERT_THAT(model.nodes, SizeIs(2));
  EXPECT_THAT(model.nodes[0].gpu_operation->code_, HasSubstr("& 3u"));
  EXPECT_THAT(model.nodes[1].gpu_operation->code_, HasSubstr("ushort4 w_init"));
  EXPECT_THAT(model.nodes[1].gpu_operation->code_, HasSubstr("& 15u"));
  EXPECT_THAT(model.nodes[1].gpu_operation->code_,
              HasSubstr("weights_zero_point"));
  EXPECT_THAT(model.nodes[1].gpu_operation->code_, HasSubstr("args.biases"));
}

TEST(PrefillTiledQuantizedFcTest, EligibilityGatesSkipUnsupportedCases) {
  ScopedEnvVar env_enable("LRT_PREFILL_TILED_FC", std::nullopt);
  ScopedEnvVar env_tile("LRT_PREFILL_TILED_FC_TILE", std::nullopt);

  // Short spatial (< 32 tokens) is skipped in favor of decode/small-W kernels.
  {
    ml_drift::GpuModelBuilder builder(MakeNvidiaOpenClGpuInfo(), {},
                                      ml_drift::CalculationsPrecision::kF32,
                                      ml_drift::TensorStorageType::kBuffer);
    auto src = builder.AddTensor(ml_drift::BHWC(1, 1, 16, 2048),
                                 ml_drift::DataType::kFloat32);
    auto weights =
        MakeQuantizedWeights(builder, 2048, 2048, ml_drift::DataType::kUint4,
                             ml_drift::DataType::kFloat32, 32, false, true);
    EXPECT_FALSE(TryAddPrefillTiledQuantizedFullyConnected(
                     &builder, src, weights, nullptr, "short")
                     .has_value());
  }

  // Apple Metal FP16 is skipped so ConvAppleMPP remains active.
  {
    ml_drift::GpuModelBuilder builder(MakeAppleMetalGpuInfo(), {},
                                      ml_drift::CalculationsPrecision::kF16,
                                      ml_drift::TensorStorageType::kBuffer);
    auto src = builder.AddTensor(ml_drift::BHWC(1, 1, 512, 2048),
                                 ml_drift::DataType::kFloat16);
    auto weights =
        MakeQuantizedWeights(builder, 2048, 2048, ml_drift::DataType::kUint4,
                             ml_drift::DataType::kFloat16, 32, false, true);
    EXPECT_FALSE(TryAddPrefillTiledQuantizedFullyConnected(
                     &builder, src, weights, nullptr, "apple_f16")
                     .has_value());
  }

  // Adreno OpenCL is skipped so conv_wave_memory remains active.
  {
    ml_drift::GpuModelBuilder builder(MakeAdrenoOpenClGpuInfo(), {},
                                      ml_drift::CalculationsPrecision::kF32,
                                      ml_drift::TensorStorageType::kBuffer);
    auto src = builder.AddTensor(ml_drift::BHWC(1, 1, 512, 2048),
                                 ml_drift::DataType::kFloat32);
    auto weights =
        MakeQuantizedWeights(builder, 2048, 2048, ml_drift::DataType::kUint4,
                             ml_drift::DataType::kFloat32, 32, false, true);
    EXPECT_FALSE(TryAddPrefillTiledQuantizedFullyConnected(
                     &builder, src, weights, nullptr, "adreno")
                     .has_value());
  }

  // Narrow unaligned long-prefill shapes (dst_slices=65) skip in auto mode.
  {
    ml_drift::GpuModelBuilder builder(MakeNvidiaOpenClGpuInfo(), {},
                                      ml_drift::CalculationsPrecision::kF32,
                                      ml_drift::TensorStorageType::kBuffer);
    auto src = builder.AddTensor(ml_drift::BHWC(1, 1, 1024, 8192),
                                 ml_drift::DataType::kFloat32);
    auto weights =
        MakeQuantizedWeights(builder, 260, 8192, ml_drift::DataType::kUint4,
                             ml_drift::DataType::kFloat32, 32, false, true);
    EXPECT_FALSE(TryAddPrefillTiledQuantizedFullyConnected(
                     &builder, src, weights, nullptr, "narrow_unaligned")
                     .has_value());
  }

  // FP32-promoted scales with FP16 inputs are skipped.
  {
    ml_drift::GpuModelBuilder builder(MakeNvidiaOpenClGpuInfo(), {},
                                      ml_drift::CalculationsPrecision::kF16,
                                      ml_drift::TensorStorageType::kBuffer);
    auto src = builder.AddTensor(ml_drift::BHWC(1, 1, 512, 2048),
                                 ml_drift::DataType::kFloat16);
    auto weights =
        MakeQuantizedWeights(builder, 2048, 2048, ml_drift::DataType::kUint4,
                             ml_drift::DataType::kFloat32, 32, false, true);
    EXPECT_FALSE(TryAddPrefillTiledQuantizedFullyConnected(
                     &builder, src, weights, nullptr, "f32_scale_in_f16")
                     .has_value());
  }

  // Block size smaller than BK=8 (group_size=1 slice) is skipped.
  {
    ml_drift::GpuModelBuilder builder(MakeNvidiaOpenClGpuInfo(), {},
                                      ml_drift::CalculationsPrecision::kF32,
                                      ml_drift::TensorStorageType::kBuffer);
    auto src = builder.AddTensor(ml_drift::BHWC(1, 1, 512, 64),
                                 ml_drift::DataType::kFloat32);
    auto weights = MakeQuantizedWeights(
        builder, 256, 64, ml_drift::DataType::kUint4,
        ml_drift::DataType::kFloat32, /*block_size=*/4, false, true);
    EXPECT_FALSE(TryAddPrefillTiledQuantizedFullyConnected(
                     &builder, src, weights, nullptr, "tiny_block")
                     .has_value());
  }

  // Output group size larger than dst_slices is skipped.
  {
    ml_drift::GpuModelBuilder builder(MakeNvidiaOpenClGpuInfo(), {},
                                      ml_drift::CalculationsPrecision::kF32,
                                      ml_drift::TensorStorageType::kBuffer);
    auto src = builder.AddTensor(ml_drift::BHWC(1, 1, 256, 512),
                                 ml_drift::DataType::kFloat32);
    auto weights = MakeQuantizedWeights(
        builder, 512, 512, ml_drift::DataType::kUint4,
        ml_drift::DataType::kFloat32, /*block_size=*/32, false, true);
    weights.desc.output_group_size = ml_drift::DivideRoundUp(512, 4) + 1;
    EXPECT_FALSE(TryAddPrefillTiledQuantizedFullyConnected(
                     &builder, src, weights, nullptr, "padded_group_size")
                     .has_value());
  }

  // Mismatched scale output channel count or bias channel count is skipped.
  {
    ml_drift::GpuModelBuilder builder(MakeNvidiaOpenClGpuInfo(), {},
                                      ml_drift::CalculationsPrecision::kF32,
                                      ml_drift::TensorStorageType::kBuffer);
    auto src = builder.AddTensor(ml_drift::BHWC(1, 1, 256, 512),
                                 ml_drift::DataType::kFloat32);
    auto weights = MakeQuantizedWeights(
        builder, 512, 512, ml_drift::DataType::kUint4,
        ml_drift::DataType::kFloat32, /*block_size=*/32, false, true);
    weights.scale_zp_shape.o = 256;
    EXPECT_FALSE(TryAddPrefillTiledQuantizedFullyConnected(
                     &builder, src, weights, nullptr, "bad_scale_o")
                     .has_value());
    weights.scale_zp_shape.o = 512;
    auto short_bias = builder.AddTensor(ml_drift::BHWC(1, 1, 1, 256),
                                        ml_drift::DataType::kFloat32);
    EXPECT_FALSE(TryAddPrefillTiledQuantizedFullyConnected(
                     &builder, src, weights, &short_bias, "short_bias")
                     .has_value());
  }

  // Non-linear kTexture2D per-channel scales are skipped because 1-arg Read
  // requires kLinear layout or kBuffer/kImageBuffer storage; blockwise scales
  // use 3-arg Read and require kHWC layout.
  {
    ml_drift::GpuModelBuilder builder(MakeNvidiaOpenClGpuInfo(), {},
                                      ml_drift::CalculationsPrecision::kF32,
                                      ml_drift::TensorStorageType::kBuffer);
    auto src = builder.AddTensor(ml_drift::BHWC(1, 1, 256, 512),
                                 ml_drift::DataType::kFloat32);
    auto weights = MakeQuantizedWeights(
        builder, 512, 512, ml_drift::DataType::kUint4,
        ml_drift::DataType::kFloat32, /*block_size=*/0, false, true);
    ml_drift::TensorDescriptor tex2d_scale_desc(
        ml_drift::DataType::kFloat32, ml_drift::TensorStorageType::kTexture2D,
        ml_drift::Layout::kHWC);
    tex2d_scale_desc.SetBHWCShape(ml_drift::BHWC(1, 1, 1, 512));
    weights.scale = builder.AddTensor(tex2d_scale_desc);
    ASSERT_EQ(weights.scale->tensor_desc.GetStorageType(),
              ml_drift::TensorStorageType::kTexture2D);
    EXPECT_FALSE(TryAddPrefillTiledQuantizedFullyConnected(
                     &builder, src, weights, nullptr, "tex2d_scale")
                     .has_value());

    auto block_weights = MakeQuantizedWeights(
        builder, 512, 512, ml_drift::DataType::kUint4,
        ml_drift::DataType::kFloat32, /*block_size=*/32, false, true);
    ml_drift::TensorDescriptor linear_scale_desc(
        ml_drift::DataType::kFloat32, ml_drift::TensorStorageType::kBuffer,
        ml_drift::Layout::kLinear);
    linear_scale_desc.SetBHWCShape(
        ml_drift::BHWC(1, 1, ml_drift::DivideRoundUp(512, 4), 16 * 4));
    block_weights.scale = builder.AddTensor(linear_scale_desc);
    EXPECT_FALSE(
        TryAddPrefillTiledQuantizedFullyConnected(
            &builder, src, block_weights, nullptr, "blockwise_linear_scale")
            .has_value());

    // Mismatched `src_shape.c != weights.shape.i` within the same 4-channel
    // slice is skipped.
    auto narrow_src = builder.AddTensor(ml_drift::BHWC(1, 1, 256, 509),
                                        ml_drift::DataType::kFloat32);
    auto valid_w = MakeQuantizedWeights(
        builder, 512, 512, ml_drift::DataType::kUint4,
        ml_drift::DataType::kFloat32, /*block_size=*/32, false, true);
    EXPECT_FALSE(TryAddPrefillTiledQuantizedFullyConnected(
                     &builder, narrow_src, valid_w, nullptr, "partial_src_c")
                     .has_value());

    // Mismatched weight storage (`kBuffer` for
    // `k2DYIsSpatialIOAndXIsOGroupI4O4`) is skipped.
    auto bad_w = MakeQuantizedWeights(
        builder, 512, 512, ml_drift::DataType::kUint4,
        ml_drift::DataType::kFloat32, /*block_size=*/32, false, true);
    bad_w.desc.layout =
        ml_drift::WeightsLayout::k2DYIsSpatialIOAndXIsOGroupI4O4;
    EXPECT_FALSE(TryAddPrefillTiledQuantizedFullyConnected(
                     &builder, src, bad_w, nullptr, "bad_weight_storage")
                     .has_value());
  }
}

TEST(PrefillTiledQuantizedFcTest,
     LowersFp16F32F16BatchedOddSrcSlicesLinkedOpsAndWebGpu) {
  ScopedEnvVar env_enable("LRT_PREFILL_TILED_FC", std::nullopt);
  ScopedEnvVar env_tile("LRT_PREFILL_TILED_FC_TILE", std::nullopt);

  // FP16 (`kF32F16`), `b > 1` + `h > 1`, odd `src_slices` (`in_ch = 260`,
  // `src_slices = 65`), plus a linked elementwise `Relu` op.
  {
    ml_drift::GpuInfo ocl = MakeNvidiaOpenClGpuInfo();
    ocl.opencl_info.extensions.push_back("cl_khr_fp16");
    ocl.opencl_info.supports_fp16 = true;
    ml_drift::GpuModelBuilder builder(ocl, {},
                                      ml_drift::CalculationsPrecision::kF32F16,
                                      ml_drift::TensorStorageType::kBuffer);
    auto src = builder.AddTensor(ml_drift::BHWC(2, 4, 16, 260),
                                 ml_drift::DataType::kFloat16);
    auto weights = MakeQuantizedWeights(
        builder, /*out_channels=*/512, /*in_channels=*/260,
        ml_drift::DataType::kUint4, ml_drift::DataType::kFloat16,
        /*block_size=*/0, /*has_zero_point=*/false, /*linear_layout=*/true);
    auto dst = TryAddPrefillTiledQuantizedFullyConnected(
        &builder, src, weights, /*biases=*/nullptr, "f32f16_bh_odd");
    ASSERT_TRUE(dst.has_value());
    EXPECT_EQ(dst->tensor_desc.GetBHWCShape(), ml_drift::BHWC(2, 4, 16, 512));
    auto fused_out = builder.Add(*dst, 1.0f);
    ml_drift::GpuModel model;
    ASSERT_OK(
        builder.GetGpuModel({src.id, weights.weights.id, weights.scale->id},
                            {fused_out.id}, &model));
    ASSERT_THAT(model.nodes, SizeIs(1));
    EXPECT_THAT(model.nodes[0].gpu_operation->code_,
                HasSubstr("__local half a_smem"));
    EXPECT_THAT(model.nodes[0].gpu_operation->code_, HasSubstr("float4 c0_0"));
  }

  // WebGPU WGSL lowering with native f16 disabled (FP32 local storage cap).
  {
    ml_drift::GpuModelBuilder builder(MakeWebGpuInfo(), {},
                                      ml_drift::CalculationsPrecision::kF32,
                                      ml_drift::TensorStorageType::kBuffer);
    auto src = builder.AddTensor(ml_drift::BHWC(1, 1, 256, 512),
                                 ml_drift::DataType::kFloat32);
    auto weights = MakeQuantizedWeights(
        builder, /*out_channels=*/512, /*in_channels=*/512,
        ml_drift::DataType::kUint4, ml_drift::DataType::kFloat32,
        /*block_size=*/32, /*has_zero_point=*/false, /*linear_layout=*/true);
    auto dst = TryAddPrefillTiledQuantizedFullyConnected(
        &builder, src, weights, /*biases=*/nullptr, "webgpu_wgsl");
    ASSERT_TRUE(dst.has_value());
    ml_drift::GpuModel model;
    ASSERT_OK(builder.GetGpuModel(
        {src.id, weights.weights.id, weights.scale->id}, {dst->id}, &model));
    ASSERT_THAT(model.nodes, SizeIs(1));
    EXPECT_THAT(model.nodes[0].gpu_operation->code_,
                Not(HasSubstr("reqd_work_group_size")));
  }
}

TEST(PrefillTiledQuantizedFcTest, HonorsEnvOverridesAndWebGpuBudget) {
  // LRT_PREFILL_TILED_FC=0 disables lowering.
  {
    ScopedEnvVar env_enable("LRT_PREFILL_TILED_FC", std::string("0"));
    ml_drift::GpuModelBuilder builder(MakeNvidiaOpenClGpuInfo(), {},
                                      ml_drift::CalculationsPrecision::kF32,
                                      ml_drift::TensorStorageType::kBuffer);
    auto src = builder.AddTensor(ml_drift::BHWC(1, 1, 1024, 2048),
                                 ml_drift::DataType::kFloat32);
    auto weights =
        MakeQuantizedWeights(builder, 4096, 2048, ml_drift::DataType::kUint4,
                             ml_drift::DataType::kFloat32, 32, false, true);
    EXPECT_FALSE(TryAddPrefillTiledQuantizedFullyConnected(
                     &builder, src, weights, nullptr, "disabled")
                     .has_value());
  }

  // LRT_PREFILL_TILED_FC=1 forces lowering on narrow unaligned shapes and
  // LRT_PREFILL_TILED_FC_TILE selects the requested tile dimensions.
  {
    ScopedEnvVar env_enable("LRT_PREFILL_TILED_FC", std::string("1"));
    ScopedEnvVar env_tile("LRT_PREFILL_TILED_FC_TILE", std::string("64x64"));
    ml_drift::GpuModelBuilder builder(MakeNvidiaOpenClGpuInfo(), {},
                                      ml_drift::CalculationsPrecision::kF32,
                                      ml_drift::TensorStorageType::kBuffer);
    auto src = builder.AddTensor(ml_drift::BHWC(1, 1, 1024, 8192),
                                 ml_drift::DataType::kFloat32);
    auto weights =
        MakeQuantizedWeights(builder, 260, 8192, ml_drift::DataType::kUint4,
                             ml_drift::DataType::kFloat32, 32, false, true);
    auto dst = TryAddPrefillTiledQuantizedFullyConnected(
        &builder, src, weights, nullptr, "forced_64x64");
    ASSERT_TRUE(dst.has_value());
    ml_drift::GpuModel model;
    ASSERT_OK(builder.GetGpuModel(
        {src.id, weights.weights.id, weights.scale->id}, {dst->id}, &model));
    ASSERT_THAT(model.nodes, SizeIs(1));
    EXPECT_EQ(model.nodes[0].gpu_operation->work_group_size_.x, 128);
    EXPECT_THAT(model.nodes[0].gpu_operation->code_,
                HasSubstr("a_smem[2][8][64]"));
    EXPECT_THAT(model.nodes[0].gpu_operation->code_,
                HasSubstr("b_smem[2][8][16]"));
  }

  // WebGPU FP32 caps tile to 128x64 (<= 12 KiB workgroup memory).
  {
    ScopedEnvVar env_enable("LRT_PREFILL_TILED_FC", std::nullopt);
    ScopedEnvVar env_tile("LRT_PREFILL_TILED_FC_TILE", std::nullopt);
    ml_drift::GpuModelBuilder builder(MakeWebGpuInfo(), {},
                                      ml_drift::CalculationsPrecision::kF32,
                                      ml_drift::TensorStorageType::kBuffer);
    auto src = builder.AddTensor(ml_drift::BHWC(1, 1, 1024, 2048),
                                 ml_drift::DataType::kFloat32);
    auto weights =
        MakeQuantizedWeights(builder, 4096, 2048, ml_drift::DataType::kUint4,
                             ml_drift::DataType::kFloat32, 32, false, true);
    auto dst = TryAddPrefillTiledQuantizedFullyConnected(&builder, src, weights,
                                                         nullptr, "webgpu_f32");
    ASSERT_TRUE(dst.has_value());
    ml_drift::GpuModel model;
    ASSERT_OK(builder.GetGpuModel(
        {src.id, weights.weights.id, weights.scale->id}, {dst->id}, &model));
    ASSERT_THAT(model.nodes, SizeIs(1));
    EXPECT_EQ(model.nodes[0].gpu_operation->work_group_size_.x, 128);
    EXPECT_THAT(model.nodes[0].gpu_operation->code_,
                HasSubstr("a_smem[2][8][128]"));
    EXPECT_THAT(model.nodes[0].gpu_operation->code_,
                HasSubstr("b_smem[2][8][16]"));
  }
}

}  // namespace
}  // namespace litert::tensor
