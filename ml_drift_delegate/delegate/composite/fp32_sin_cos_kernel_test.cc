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

#include "ml_drift_delegate/delegate/composite/fp32_sin_cos_kernel.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/kernels/tests/kernel_test.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/testing_util.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift

namespace litert::ml_drift {
namespace {

using ::ml_drift::BHWC;
using ::ml_drift::CalculationsPrecision;
using ::ml_drift::DataType;
using ::ml_drift::GpuModel;
using ::ml_drift::GpuModelBuilder;
using ::ml_drift::GpuModelBuilderOptions;
using ::ml_drift::Layout;
using ::ml_drift::Node;
using ::ml_drift::Tensor;
using ::ml_drift::TensorDescriptor;
using ::ml_drift::TensorFloat32;
using ::ml_drift::TensorStorageType;
using ::ml_drift::Value;
using ::testing::Combine;
using ::testing::FloatNear;
using ::testing::Pointwise;
using ::testing::TestParamInfo;
using ::testing::ValuesIn;

template <DataType PosType = DataType::kInt32, typename T = int32_t>
absl::Status RunFp32SinCosTest(
    ::ml_drift::TestExecutionEnvironment& env, CalculationsPrecision precision,
    TensorStorageType storage, const BHWC& pos_shape, const BHWC& dst_shape,
    const std::vector<T>& pos_data, const std::vector<float>& freq, bool is_div,
    bool emit_sin, bool emit_cos, std::vector<float>* sin_out_actual = nullptr,
    std::vector<float>* cos_out_actual = nullptr,
    Layout pos_layout_override = Layout::kUnknown,
    TensorStorageType pos_storage_override = TensorStorageType::kUnknown) {
  const DataType dst_type = ::ml_drift::DeduceDataTypeFromPrecision(precision);
  GpuModelBuilderOptions options;
  options.storage = storage;
  GpuModelBuilder builder(env.GetGpuInfo(), options);

  // Upload integer positions as a constant tensor with the test storage type
  // and layout so we exercise BUFFER, TEXTURE_2D, SINGLE_TEXTURE_2D, and
  // batch/non-batch axes.
  Tensor<BHWC, PosType> pos_cpu;
  pos_cpu.shape = pos_shape;
  pos_cpu.data = pos_data;
  const Layout pos_layout =
      pos_layout_override != Layout::kUnknown
          ? pos_layout_override
          : (pos_shape.b > 1 ? Layout::kBHWC : Layout::kHWC);
  const TensorStorageType pos_storage =
      pos_storage_override != TensorStorageType::kUnknown ? pos_storage_override
                                                          : storage;
  TensorDescriptor pos_desc(PosType, pos_storage, pos_layout);
  ABSL_RETURN_IF_ERROR(
      pos_desc.UpdateToSupportedStorageType(env.GetGpuInfo(), pos_shape));
  pos_desc.UploadData(pos_cpu);
  auto pos = builder.AddConstantTensor(std::move(pos_desc));

  Fp32SinCosAttributes attr;
  attr.freq = freq;
  attr.is_div = is_div;
  attr.emit_sin = emit_sin;
  attr.emit_cos = emit_cos;

  Node node = {1, {}};
  node.operation.type = std::string(kFp32SinCosType);
  node.operation.attributes = attr;

  Value pos_val{pos.id, {PosType, pos_shape}, {}};
  std::vector<Value> out_vals;
  std::vector<Value*> out_val_ptrs;
  std::vector<std::pair<::ml_drift::ValueId, ::ml_drift::ValueId>> out_refs;
  std::vector<TensorFloat32> out_cpus;

  if (emit_sin) {
    auto sin_h = builder.AddTensor(dst_shape, dst_type);
    out_vals.push_back(Value{sin_h.id, {dst_type, dst_shape}, {}});
    out_refs.push_back(
        {sin_h.id, static_cast<::ml_drift::ValueId>(out_refs.size())});
    TensorFloat32 t;
    t.shape = dst_shape;
    t.data.resize(dst_shape.DimensionsProduct());
    out_cpus.push_back(std::move(t));
  }
  if (emit_cos) {
    auto cos_h = builder.AddTensor(dst_shape, dst_type);
    out_vals.push_back(Value{cos_h.id, {dst_type, dst_shape}, {}});
    out_refs.push_back(
        {cos_h.id, static_cast<::ml_drift::ValueId>(out_refs.size())});
    TensorFloat32 t;
    t.shape = dst_shape;
    t.data.resize(dst_shape.DimensionsProduct());
    out_cpus.push_back(std::move(t));
  }
  for (Value& v : out_vals) out_val_ptrs.push_back(&v);

  ABSL_RETURN_IF_ERROR(
      CreateFp32SinCosFromNode({&pos_val}, out_val_ptrs, node, &builder));

  GpuModel gpu_model;
  ABSL_RETURN_IF_ERROR(builder.GetGpuModel({}, out_refs, &gpu_model));

  std::vector<TensorFloat32*> out_ptrs;
  for (TensorFloat32& t : out_cpus) out_ptrs.push_back(&t);
  ABSL_RETURN_IF_ERROR(env.ExecuteGpuModel({}, out_ptrs, &gpu_model));

  const int spatial = dst_shape.b * dst_shape.h * dst_shape.w;
  const int channels = dst_shape.c;
  std::vector<float> angles(spatial * channels);
  std::vector<float> expected_sin(spatial * channels);
  std::vector<float> expected_cos(spatial * channels);
  for (int i = 0; i < spatial; ++i) {
    const float p =
        static_cast<float>(pos_data.size() == 1 ? pos_data[0] : pos_data[i]);
    for (int c = 0; c < channels; ++c) {
      const float angle = is_div ? (p / freq[c]) : (p * freq[c]);
      angles[i * channels + c] = angle;
      expected_sin[i * channels + c] =
          static_cast<float>(std::sin(static_cast<double>(angle)));
      expected_cos[i * channels + c] =
          static_cast<float>(std::cos(static_cast<double>(angle)));
    }
  }

  // DIV divisors are folded on CPU to FP32 reciprocals and multiplied on GPU
  // (`pos * float(1.0 / double(timescale))`), allowing up to 1 ULP on the
  // angle relative to IEEE FP32 division; since |d/dx sin(x)|, |d/dx cos(x)|
  // <= 1, scale the F32 DIV tolerance with the angle ULP.
  auto check_output = [&](const std::vector<float>& actual,
                          const std::vector<float>& expected) {
    ASSERT_EQ(actual.size(), expected.size());
    if (precision == CalculationsPrecision::kF32 && is_div) {
      for (size_t idx = 0; idx < expected.size(); ++idx) {
        const float a = std::abs(angles[idx]);
        const float ulp =
            std::isfinite(a)
                ? (std::nextafter(a, std::numeric_limits<float>::infinity()) -
                   a)
                : 0.0f;
        const float elem_tol = std::max(1e-5f, 2.0f * ulp);
        EXPECT_NEAR(actual[idx], expected[idx], elem_tol) << "index=" << idx;
      }
    } else {
      const float tol =
          precision == CalculationsPrecision::kF32 ? 1e-5f : 2e-3f;
      EXPECT_THAT(actual, Pointwise(FloatNear(tol), expected));
    }
  };

  size_t out_idx = 0;
  if (emit_sin) {
    check_output(out_cpus[out_idx].data, expected_sin);
    if (sin_out_actual != nullptr) *sin_out_actual = out_cpus[out_idx].data;
    ++out_idx;
  }
  if (emit_cos) {
    check_output(out_cpus[out_idx].data, expected_cos);
    if (cos_out_actual != nullptr) *cos_out_actual = out_cpus[out_idx].data;
  }
  return absl::OkStatus();
}

class Fp32SinCosKernelTest : public ::ml_drift::FloatTest {
 public:
  void SetUp() override {
    if (!exec_env) {
      GTEST_SKIP() << "TestExecutionEnvironment not initialized.";
    }
    const DataType data_type =
        ::ml_drift::DeduceDataTypeFromPrecision(precision());
    if (!exec_env->IsStorageSupported(storage(), data_type) ||
        !exec_env->IsStorageSupported(storage(), DataType::kInt32)) {
      GTEST_SKIP() << "Unsupported storage/dtype combination.";
    }
  }
};

// Regression test for b/572432601: positions past 2048 (and up to 1,000,000)
// must remain distinct and accurate under FP16 activations.
TEST_P(Fp32SinCosKernelTest, HighPositionsAbove2048StayDistinctInFp16) {
  const std::vector<int32_t> positions = {
      0,    1,    1651, 2047, 2048,  2049,  2051,   2052,    2053,
      4095, 4096, 4097, 8191, 32767, 65535, 131071, 1000000,
  };
  constexpr int kFreqDim = 128;
  std::vector<float> inv_freq(kFreqDim);
  for (int i = 0; i < kFreqDim; ++i) {
    inv_freq[i] =
        1.0f / std::pow(10000.0f, 2.0f * static_cast<float>(i) / 256.0f);
  }
  std::vector<float> sin_actual;
  ASSERT_OK(RunFp32SinCosTest(*exec_env, precision(), storage(),
                              /*pos_shape=*/BHWC(1, 1, 17, 1),
                              /*dst_shape=*/BHWC(1, 17, 1, kFreqDim), positions,
                              inv_freq, /*is_div=*/false,
                              /*emit_sin=*/true, /*emit_cos=*/true,
                              &sin_actual));
  // Indices 4 and 5 are positions 2048 and 2049; in broken FP16 CAST they both
  // rounded to 2048 and produced identical sin values at channel 0 (freq=1.0).
  EXPECT_GT(std::abs(sin_actual[5 * kFreqDim] - sin_actual[4 * kFreqDim]),
            0.1f);
  // Indices 6, 7, 8 are 2051, 2052, 2053 (all rounded to 2052 in FP16).
  EXPECT_GT(std::abs(sin_actual[6 * kFreqDim] - sin_actual[7 * kFreqDim]),
            0.1f);
}

TEST_P(Fp32SinCosKernelTest, Gemma4GlobalPartialRopeWithTinyAndZeroFreqs) {
  const std::vector<int32_t> positions = {2049, 4097, 16385, 32767};
  constexpr int kFreqDim = 256;
  std::vector<float> inv_freq(kFreqDim, 0.0f);
  for (int i = 0; i < 64; ++i) {
    inv_freq[i] =
        1.0f / std::pow(1000000.0f, 2.0f * static_cast<float>(i) / 512.0f);
  }
  // Include a subnormal-in-FP16 frequency (1e-6) to verify FP32 constant
  // upload.
  inv_freq[63] = 1e-6f;
  ASSERT_OK(RunFp32SinCosTest(*exec_env, precision(), storage(),
                              /*pos_shape=*/BHWC(1, 1, 4, 1),
                              /*dst_shape=*/BHWC(1, 4, 1, kFreqDim), positions,
                              inv_freq, /*is_div=*/false,
                              /*emit_sin=*/true, /*emit_cos=*/true));
}

TEST_P(Fp32SinCosKernelTest, VariousPositionLayoutsAndBatchedShapes) {
  const std::vector<int32_t> positions = {-2049, -1,   2048, 2049,
                                          4096,  4097, 8192, 8193};
  const std::vector<float> freq = {1.0f,   0.5f,  0.1f,  0.01f,
                                   0.001f, 1e-4f, 1e-5f, 1e-6f};

  // 1D pos [8] -> BHWC(8, 1, 1, 1) (pos has batch, dst does not).
  ASSERT_OK(RunFp32SinCosTest(*exec_env, precision(), storage(),
                              /*pos_shape=*/BHWC(8, 1, 1, 1),
                              /*dst_shape=*/BHWC(1, 8, 1, 8), positions, freq,
                              /*is_div=*/false, /*emit_sin=*/true,
                              /*emit_cos=*/true));

  // 2D pos [1, 8] -> BHWC(1, 1, 1, 8) (pos has C > 1).
  ASSERT_OK(RunFp32SinCosTest(*exec_env, precision(), storage(),
                              /*pos_shape=*/BHWC(1, 1, 1, 8),
                              /*dst_shape=*/BHWC(1, 8, 1, 8), positions, freq,
                              /*is_div=*/false, /*emit_sin=*/true,
                              /*emit_cos=*/true));

  // Batched pos BHWC(2, 1, 4, 1) -> dst BHWC(2, 4, 1, 8).
  ASSERT_OK(RunFp32SinCosTest(*exec_env, precision(), storage(),
                              /*pos_shape=*/BHWC(2, 1, 4, 1),
                              /*dst_shape=*/BHWC(2, 4, 1, 8), positions, freq,
                              /*is_div=*/false, /*emit_sin=*/true,
                              /*emit_cos=*/true));

  // Scalar broadcast pos [1, 1, 1, 1] -> dst [1, 4, 1, 8].
  ASSERT_OK(RunFp32SinCosTest(*exec_env, precision(), storage(),
                              /*pos_shape=*/BHWC(1, 1, 1, 1),
                              /*dst_shape=*/BHWC(1, 4, 1, 8), {2049}, freq,
                              /*is_div=*/false, /*emit_sin=*/true,
                              /*emit_cos=*/true));

  // Single-token decode (B=H=W=1) takes scalar fast path without linear_idx.
  ASSERT_OK(RunFp32SinCosTest(*exec_env, precision(), storage(),
                              /*pos_shape=*/BHWC(1, 1, 1, 1),
                              /*dst_shape=*/BHWC(1, 1, 1, 8), {2049}, freq,
                              /*is_div=*/false, /*emit_sin=*/true,
                              /*emit_cos=*/true));

  // Layout::kLinear pos (non-scalar and scalar) -> dst [1, 8, 1, 8].
  ASSERT_OK(RunFp32SinCosTest(*exec_env, precision(), storage(),
                              /*pos_shape=*/BHWC(1, 1, 1, 8),
                              /*dst_shape=*/BHWC(1, 8, 1, 8), positions, freq,
                              /*is_div=*/false, /*emit_sin=*/true,
                              /*emit_cos=*/true, /*sin_out_actual=*/nullptr,
                              /*cos_out_actual=*/nullptr, Layout::kLinear));
  ASSERT_OK(RunFp32SinCosTest(*exec_env, precision(), storage(),
                              /*pos_shape=*/BHWC(1, 1, 1, 1),
                              /*dst_shape=*/BHWC(1, 4, 1, 8), {4097}, freq,
                              /*is_div=*/false, /*emit_sin=*/true,
                              /*emit_cos=*/true, /*sin_out_actual=*/nullptr,
                              /*cos_out_actual=*/nullptr, Layout::kLinear));

  // Batched c > 1 pos BHWC(2, 1, 1, 4) -> exercises pos_b + ReadPerChannel.
  ASSERT_OK(RunFp32SinCosTest(*exec_env, precision(), storage(),
                              /*pos_shape=*/BHWC(2, 1, 1, 4),
                              /*dst_shape=*/BHWC(2, 4, 1, 8), positions, freq,
                              /*is_div=*/false, /*emit_sin=*/true,
                              /*emit_cos=*/true));

  // 2D spatial (h > 1, w > 1) both unbatched and batched.
  ASSERT_OK(RunFp32SinCosTest(*exec_env, precision(), storage(),
                              /*pos_shape=*/BHWC(1, 2, 4, 1),
                              /*dst_shape=*/BHWC(1, 2, 4, 8), positions, freq,
                              /*is_div=*/false, /*emit_sin=*/true,
                              /*emit_cos=*/true));
  ASSERT_OK(RunFp32SinCosTest(*exec_env, precision(), storage(),
                              /*pos_shape=*/BHWC(2, 2, 2, 1),
                              /*dst_shape=*/BHWC(2, 2, 2, 8), positions, freq,
                              /*is_div=*/false, /*emit_sin=*/true,
                              /*emit_cos=*/true));

  // SINGLE_TEXTURE_2D position storage (automatically selected by ML Drift for
  // c < 4 tensors on Metal and texture-backed backends): test both c = 1 and
  // c = 3 (ReadPerChannel).
  const auto supports_single_tex = [&](const BHWC& shape) {
    return TensorDescriptor(DataType::kInt32,
                            TensorStorageType::kSingleTexture2D, Layout::kHWC)
        .CanCreateTensorWithShape(exec_env->GetGpuInfo(), shape)
        .ok();
  };
  if (supports_single_tex(BHWC(1, 1, 8, 1))) {
    ASSERT_OK(RunFp32SinCosTest(
        *exec_env, precision(), storage(), /*pos_shape=*/BHWC(1, 1, 8, 1),
        /*dst_shape=*/BHWC(1, 8, 1, 8), positions, freq, /*is_div=*/false,
        /*emit_sin=*/true, /*emit_cos=*/true, /*sin_out_actual=*/nullptr,
        /*cos_out_actual=*/nullptr, Layout::kHWC,
        TensorStorageType::kSingleTexture2D));
  }
  if (supports_single_tex(BHWC(1, 2, 1, 3))) {
    const std::vector<int32_t> pos_6 = {-2049, 0, 2048, 2049, 4097, 8193};
    ASSERT_OK(RunFp32SinCosTest(
        *exec_env, precision(), storage(), /*pos_shape=*/BHWC(1, 2, 1, 3),
        /*dst_shape=*/BHWC(1, 6, 1, 8), pos_6, freq, /*is_div=*/false,
        /*emit_sin=*/true, /*emit_cos=*/true, /*sin_out_actual=*/nullptr,
        /*cos_out_actual=*/nullptr, Layout::kHWC,
        TensorStorageType::kSingleTexture2D));
  }
}

TEST_P(Fp32SinCosKernelTest, DivModeNonMultipleOf4ChannelsAndSingleOutputs) {
  const float kInf = std::numeric_limits<float>::infinity();
  const std::vector<int32_t> positions = {2049, 4097, 8193};
  // 6 channels (not divisible by 4) + +inf non-rotating channels.
  const std::vector<float> timescale = {1.0f,    10.0f, 100.0f,
                                        1000.0f, kInf,  kInf};

  // Both sin and cos in DIV mode.
  ASSERT_OK(RunFp32SinCosTest(*exec_env, precision(), storage(),
                              /*pos_shape=*/BHWC(1, 1, 3, 1),
                              /*dst_shape=*/BHWC(1, 3, 1, 6), positions,
                              timescale, /*is_div=*/true, /*emit_sin=*/true,
                              /*emit_cos=*/true));

  // SIN-only and COS-only modes.
  ASSERT_OK(RunFp32SinCosTest(*exec_env, precision(), storage(),
                              /*pos_shape=*/BHWC(1, 1, 3, 1),
                              /*dst_shape=*/BHWC(1, 3, 1, 6), positions,
                              timescale, /*is_div=*/true, /*emit_sin=*/true,
                              /*emit_cos=*/false));
  ASSERT_OK(RunFp32SinCosTest(*exec_env, precision(), storage(),
                              /*pos_shape=*/BHWC(1, 1, 3, 1),
                              /*dst_shape=*/BHWC(1, 3, 1, 6), positions,
                              timescale, /*is_div=*/true, /*emit_sin=*/false,
                              /*emit_cos=*/true));
}

TEST_P(Fp32SinCosKernelTest, SupportsUint32Int16Uint16Positions) {
  const std::vector<float> freq = {1.0f, 0.25f, 0.01f, 1e-5f};
  if (exec_env->IsStorageSupported(storage(), DataType::kUint32)) {
    const std::vector<uint32_t> pos_u32 = {0u, 2049u, 4097u, 65535u};
    ASSERT_OK(RunFp32SinCosTest<DataType::kUint32>(
        *exec_env, precision(), storage(), /*pos_shape=*/BHWC(1, 1, 4, 1),
        /*dst_shape=*/BHWC(1, 4, 1, 4), pos_u32, freq, /*is_div=*/false,
        /*emit_sin=*/true, /*emit_cos=*/true));
  }
  if (exec_env->IsStorageSupported(storage(), DataType::kInt16)) {
    const std::vector<int16_t> pos_i16 = {-2049, 0, 2049, 16385};
    ASSERT_OK(RunFp32SinCosTest<DataType::kInt16>(
        *exec_env, precision(), storage(), /*pos_shape=*/BHWC(1, 1, 4, 1),
        /*dst_shape=*/BHWC(1, 4, 1, 4), pos_i16, freq, /*is_div=*/false,
        /*emit_sin=*/true, /*emit_cos=*/true));
  }
  if (exec_env->IsStorageSupported(storage(), DataType::kUint16)) {
    const std::vector<uint16_t> pos_u16 = {0u, 2049u, 4097u, 40001u};
    ASSERT_OK(RunFp32SinCosTest<DataType::kUint16>(
        *exec_env, precision(), storage(), /*pos_shape=*/BHWC(1, 1, 4, 1),
        /*dst_shape=*/BHWC(1, 4, 1, 4), pos_u16, freq, /*is_div=*/false,
        /*emit_sin=*/true, /*emit_cos=*/true));
  }
}

TEST(Fp32SinCosKernelValidationTest, RejectsUnsupportedLayoutsAndMismatches) {
  if (!exec_env) {
    GTEST_SKIP() << "TestExecutionEnvironment not initialized.";
  }

  auto make_desc = [](DataType dtype, Layout layout, const BHWC& shape) {
    TensorDescriptor desc(dtype, TensorStorageType::kBuffer, layout);
    desc.SetBHWCShape(shape);
    return desc;
  };

  auto lower = [&](const TensorDescriptor& pos_desc,
                   const std::vector<TensorDescriptor>& dst_descs,
                   bool emit_sin, bool emit_cos,
                   std::vector<float> freq = {1.0f, 0.5f, 0.25f, 0.125f},
                   bool is_div = false) -> absl::Status {
    GpuModelBuilderOptions options;
    options.storage = TensorStorageType::kBuffer;
    GpuModelBuilder builder(exec_env->GetGpuInfo(), options);
    auto pos_h = builder.AddTensor(pos_desc);
    Value pos_val{
        pos_h.id, {pos_desc.GetDataType(), pos_desc.GetBHWCShape()}, {}};

    std::vector<Value> out_vals;
    std::vector<Value*> out_val_ptrs;
    out_vals.reserve(dst_descs.size());
    for (const TensorDescriptor& dst_desc : dst_descs) {
      auto dst_h = builder.AddTensor(dst_desc);
      out_vals.push_back(Value{
          dst_h.id, {dst_desc.GetDataType(), dst_desc.GetBHWCShape()}, {}});
    }
    for (Value& v : out_vals) out_val_ptrs.push_back(&v);

    Fp32SinCosAttributes attr;
    attr.freq = std::move(freq);
    attr.is_div = is_div;
    attr.emit_sin = emit_sin;
    attr.emit_cos = emit_cos;

    Node node = {1, {}};
    node.operation.type = std::string(kFp32SinCosType);
    node.operation.attributes = attr;
    return CreateFp32SinCosFromNode({&pos_val}, out_val_ptrs, node, &builder);
  };

  const BHWC dst_shape(1, 4, 1, 4);
  const TensorDescriptor valid_dst =
      make_desc(DataType::kFloat32, Layout::kHWC, dst_shape);
  const TensorDescriptor valid_pos =
      make_desc(DataType::kInt32, Layout::kHWC, BHWC(1, 4, 1, 1));

  // Layout::kLinear pos with non-unit b/h/w would read out of bounds.
  EXPECT_EQ(
      lower(make_desc(DataType::kInt32, Layout::kLinear, BHWC(2, 1, 1, 2)),
            {valid_dst}, /*emit_sin=*/true, /*emit_cos=*/false)
          .code(),
      absl::StatusCode::kInvalidArgument);
  // Layout::kLinear pos with b=h=w=1 and c == dst_spatial is valid.
  EXPECT_OK(
      lower(make_desc(DataType::kInt32, Layout::kLinear, BHWC(1, 1, 1, 4)),
            {valid_dst}, /*emit_sin=*/true, /*emit_cos=*/false));
  // Layout::kHW is rejected for both pos and dst.
  EXPECT_EQ(lower(make_desc(DataType::kInt32, Layout::kHW, BHWC(1, 4, 1, 1)),
                  {valid_dst}, /*emit_sin=*/true, /*emit_cos=*/false)
                .code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(
      lower(valid_pos, {make_desc(DataType::kFloat32, Layout::kHW, dst_shape)},
            /*emit_sin=*/true, /*emit_cos=*/false)
          .code(),
      absl::StatusCode::kInvalidArgument);
  // Layout::kHWC with batch > 1 is rejected for pos and dst.
  EXPECT_EQ(lower(make_desc(DataType::kInt32, Layout::kHWC, BHWC(2, 2, 1, 1)),
                  {valid_dst}, /*emit_sin=*/true, /*emit_cos=*/false)
                .code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(
      lower(valid_pos,
            {make_desc(DataType::kFloat32, Layout::kHWC, BHWC(2, 2, 1, 4))},
            /*emit_sin=*/true, /*emit_cos=*/false)
          .code(),
      absl::StatusCode::kInvalidArgument);
  // Mismatched batch axis (kHWC vs kBHWC) between sin and cos is rejected.
  EXPECT_EQ(lower(valid_pos,
                  {valid_dst,
                   make_desc(DataType::kFloat32, Layout::kBHWC, dst_shape)},
                  /*emit_sin=*/true, /*emit_cos=*/true)
                .code(),
            absl::StatusCode::kInvalidArgument);
  // Non-positive dimensions on pos or dst are rejected.
  EXPECT_EQ(lower(make_desc(DataType::kInt32, Layout::kHWC, BHWC(1, 0, 1, 1)),
                  {valid_dst}, /*emit_sin=*/true, /*emit_cos=*/false)
                .code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(
      lower(valid_pos,
            {make_desc(DataType::kFloat32, Layout::kHWC, BHWC(1, 4, 1, 0))},
            /*emit_sin=*/true, /*emit_cos=*/false, /*freq=*/{})
          .code(),
      absl::StatusCode::kInvalidArgument);
  // Non-float output dtype is rejected.
  EXPECT_EQ(
      lower(valid_pos, {make_desc(DataType::kInt32, Layout::kHWC, dst_shape)},
            /*emit_sin=*/true, /*emit_cos=*/false)
          .code(),
      absl::StatusCode::kInvalidArgument);
  // Unsupported position dtypes (non-integer / bool) are rejected.
  EXPECT_EQ(lower(make_desc(DataType::kFloat32, Layout::kHWC, BHWC(1, 4, 1, 1)),
                  {valid_dst}, /*emit_sin=*/true, /*emit_cos=*/false)
                .code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(lower(make_desc(DataType::kBool, Layout::kHWC, BHWC(1, 4, 1, 1)),
                  {valid_dst}, /*emit_sin=*/true, /*emit_cos=*/false)
                .code(),
            absl::StatusCode::kInvalidArgument);
  // Invalid frequencies (NaN/zero/overflowing-reciprocal for DIV, non-finite
  // for MUL) are rejected.
  const float kNan = std::numeric_limits<float>::quiet_NaN();
  const float kInf = std::numeric_limits<float>::infinity();
  EXPECT_EQ(lower(valid_pos, {valid_dst}, /*emit_sin=*/true, /*emit_cos=*/false,
                  {1.0f, 0.0f, 2.0f, 4.0f}, /*is_div=*/true)
                .code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(lower(valid_pos, {valid_dst}, /*emit_sin=*/true, /*emit_cos=*/false,
                  {1.0f, kNan, 2.0f, 4.0f}, /*is_div=*/true)
                .code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(lower(valid_pos, {valid_dst}, /*emit_sin=*/true, /*emit_cos=*/false,
                  {1.0f, 1e-40f, 2.0f, 4.0f}, /*is_div=*/true)
                .code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(lower(valid_pos, {valid_dst}, /*emit_sin=*/true, /*emit_cos=*/false,
                  {1.0f, 1e-40f, kInf, 4.0f}, /*is_div=*/true)
                .code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(lower(valid_pos, {valid_dst}, /*emit_sin=*/true, /*emit_cos=*/false,
                  {1.0f, kInf, 0.5f, 0.25f}, /*is_div=*/false)
                .code(),
            absl::StatusCode::kInvalidArgument);
}

INSTANTIATE_TEST_SUITE_P(
    Fp32SinCosKernelTestSuite, Fp32SinCosKernelTest,
    Combine(ValuesIn({CalculationsPrecision::kF32, CalculationsPrecision::kF16,
                      CalculationsPrecision::kF32F16}),
            ValuesIn({TensorStorageType::kBuffer,
                      TensorStorageType::kTexture2D})),
    [](const TestParamInfo<Fp32SinCosKernelTest::ParamType>& info) {
      return ::ml_drift::ToString(info.param);
    });

}  // namespace
}  // namespace litert::ml_drift
