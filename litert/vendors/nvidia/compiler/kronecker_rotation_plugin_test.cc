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

#include "litert/vendors/nvidia/compiler/kronecker_rotation_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/compiler/moe_plugin.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/moe_ext_reference.h"

namespace litert::nvidia {
namespace {

namespace ref = litert::nvidia::moe_ext_reference;

struct CudaFree {
  void operator()(void* p) const { cudaFree(p); }
};
using DeviceBytes = std::unique_ptr<void, CudaFree>;

DeviceBytes ToDevice(const void* data, size_t bytes) {
  void* p = nullptr;
  if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
  if (data != nullptr) {
    EXPECT_EQ(cudaMemcpy(p, data, bytes, cudaMemcpyHostToDevice), cudaSuccess);
  }
  return DeviceBytes(p);
}

// Whether LiteRtNvidiaLaunchMoeHiddenRotation runs two stages in one launch
// (LITERT_NVIDIA_MOE_ROTATION_FUSED is not 0): which rounding the plugin's
// output has (ref::RotateHiddenBf16AsLaunched).
bool RotationFusedFromEnvironment() {
  const char* value = std::getenv("LITERT_NVIDIA_MOE_ROTATION_FUSED");
  return value == nullptr || std::strcmp(value, "0") != 0;
}

std::vector<float> MakeIdentity(int32_t n) {
  std::vector<float> mat(static_cast<size_t>(n) * n, 0.0f);
  for (int32_t i = 0; i < n; ++i) mat[static_cast<size_t>(i) * n + i] = 1.0f;
  return mat;
}

std::vector<float> MakeOrthogonal(int32_t n, uint32_t seed) {
  if (n <= 1) return std::vector<float>(static_cast<size_t>(n) * n, 1.0f);
  if (n == 2) {
    const double th = 0.6 + 0.1 * static_cast<double>(seed % 7u);
    const float c = static_cast<float>(std::cos(th));
    const float s = static_cast<float>(std::sin(th));
    return {c, -s, s, c};
  }
  std::mt19937 rng(seed);
  std::normal_distribution<double> dist(0.0, 1.0);
  const size_t sn = static_cast<size_t>(n);
  std::vector<double> q(sn * sn, 0.0);
  for (size_t r = 0; r < sn; ++r) q[r * sn + ((r + 1) % sn)] = 1.0;
  for (int step = 0; step < 4; ++step) {
    std::vector<double> v(sn);
    double norm_sq = 0.0;
    for (size_t i = 0; i < sn; ++i) {
      v[i] = dist(rng);
      norm_sq += v[i] * v[i];
    }
    if (norm_sq < 1e-12) continue;
    const double scale = 2.0 / norm_sq;
    std::vector<double> next(q.size(), 0.0);
    for (size_t r = 0; r < sn; ++r) {
      double dot = 0.0;
      for (size_t k = 0; k < sn; ++k) dot += q[r * sn + k] * v[k];
      for (size_t c = 0; c < sn; ++c) {
        next[r * sn + c] = q[r * sn + c] - scale * dot * v[c];
      }
    }
    q = std::move(next);
  }
  std::vector<float> out(q.size());
  for (size_t i = 0; i < q.size(); ++i) out[i] = static_cast<float>(q[i]);
  return out;
}

std::vector<float> TransposeMatrix(const std::vector<float>& mat, int32_t n) {
  std::vector<float> out(mat.size());
  for (int32_t r = 0; r < n; ++r) {
    for (int32_t c = 0; c < n; ++c) {
      out[static_cast<size_t>(c) * n + r] = mat[static_cast<size_t>(r) * n + c];
    }
  }
  return out;
}

void ExpectNonSymmetric(const std::vector<float>& mat, int32_t n) {
  if (n <= 1) return;
  float max_asym = 0.0f;
  for (int32_t r = 0; r < n; ++r) {
    for (int32_t c = r + 1; c < n; ++c) {
      max_asym =
          std::max(max_asym, std::fabs(mat[static_cast<size_t>(r) * n + c] -
                                       mat[static_cast<size_t>(c) * n + r]));
    }
  }
  EXPECT_GT(max_asym, 1e-2f);
}

// Runs the plugin on x_bf16 [rows, dim]; with `in_place` its output is its
// input's buffer.
std::vector<uint16_t> RunPlugin(nvinfer1::IPluginV3* plugin, int32_t rows,
                                int32_t dim, int32_t d,
                                const std::vector<uint16_t>& x_bf16,
                                const std::vector<float>& q2,
                                const std::vector<float>* q1 = nullptr,
                                bool in_place = false) {
  auto* build = static_cast<nvinfer1::IPluginV3OneBuild*>(
      plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD));
  auto* rt = static_cast<nvinfer1::IPluginV3OneRuntime*>(
      plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  std::unique_ptr<nvinfer1::IPluginV3> attached(rt->attachToContext(nullptr));
  EXPECT_NE(attached, nullptr);
  auto* art = static_cast<nvinfer1::IPluginV3OneRuntime*>(
      attached->getCapabilityInterface(
          nvinfer1::PluginCapabilityType::kRUNTIME));

  const int num_in = q1 != nullptr ? 3 : 2;
  std::vector<nvinfer1::DynamicPluginTensorDesc> dyn_in(num_in);
  dyn_in[0].desc.dims = nvinfer1::Dims3{1, rows, dim};
  dyn_in[0].desc.type = nvinfer1::DataType::kBF16;
  dyn_in[0].desc.format = nvinfer1::TensorFormat::kLINEAR;
  dyn_in[0].max = dyn_in[0].desc.dims;
  dyn_in[1].desc.dims = nvinfer1::Dims2{d, d};
  dyn_in[1].desc.type = nvinfer1::DataType::kFLOAT;
  dyn_in[1].desc.format = nvinfer1::TensorFormat::kLINEAR;
  dyn_in[1].max = dyn_in[1].desc.dims;
  if (q1 != nullptr) {
    const int32_t m = dim / d;
    dyn_in[2].desc.dims = nvinfer1::Dims2{m, m};
    dyn_in[2].desc.type = nvinfer1::DataType::kFLOAT;
    dyn_in[2].desc.format = nvinfer1::TensorFormat::kLINEAR;
    dyn_in[2].max = dyn_in[2].desc.dims;
  }
  nvinfer1::DynamicPluginTensorDesc dyn_out{};
  dyn_out.desc = dyn_in[0].desc;
  dyn_out.max = dyn_in[0].max;
  EXPECT_EQ(build->configurePlugin(dyn_in.data(), num_in, &dyn_out, 1), 0);
  EXPECT_EQ(build->getWorkspaceSize(dyn_in.data(), num_in, &dyn_out, 1), 0u);

  std::vector<nvinfer1::PluginTensorDesc> descs(num_in);
  for (int i = 0; i < num_in; ++i) descs[i] = dyn_in[i].desc;
  EXPECT_EQ(art->onShapeChange(descs.data(), num_in, &dyn_out.desc, 1), 0);

  auto d_x = ToDevice(x_bf16.data(), x_bf16.size() * sizeof(uint16_t));
  auto d_q2 = ToDevice(q2.data(), q2.size() * sizeof(float));
  DeviceBytes d_q1 = q1 != nullptr
                         ? ToDevice(q1->data(), q1->size() * sizeof(float))
                         : nullptr;
  auto d_out = ToDevice(nullptr, x_bf16.size() * sizeof(uint16_t));

  std::vector<const void*> ptrs = {d_x.get(), d_q2.get()};
  if (q1 != nullptr) ptrs.push_back(d_q1.get());
  void* outs[1] = {in_place ? d_x.get() : d_out.get()};

  EXPECT_EQ(art->enqueue(descs.data(), &dyn_out.desc, ptrs.data(), outs,
                         nullptr, nullptr),
            0);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  // Input buffer must remain untouched.
  std::vector<uint16_t> x_after(x_bf16.size());
  EXPECT_EQ(
      cudaMemcpy(x_after.data(), d_x.get(), x_after.size() * sizeof(uint16_t),
                 cudaMemcpyDeviceToHost),
      cudaSuccess);
  if (in_place) return x_after;
  EXPECT_EQ(x_after, x_bf16);

  std::vector<uint16_t> out(x_bf16.size());
  EXPECT_EQ(cudaMemcpy(out.data(), d_out.get(), out.size() * sizeof(uint16_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  return out;
}

TEST(KroneckerRotationPluginTest, BitExactAgainstReferenceOneAndTwoStage) {
  // Registration must be pulled in through EnsureMoePluginRegistered().
  EnsureMoePluginRegistered();

  struct ShapeCase {
    int32_t d;
    int32_t m;
  };
  // The last two have a block size and a block count beyond what the kernel
  // that rotates out of place in one launch takes: those rows are copied and
  // rotated in place.
  const std::vector<ShapeCase> shapes = {
      {32, 4}, {16, 8}, {64, 1}, {320, 4}, {4, 320}};
  for (const ShapeCase& sc : shapes) {
    const int32_t dim = sc.d * sc.m;
    const std::vector<float> id_q2 = MakeIdentity(sc.d);
    const std::vector<float> id_q1 = MakeIdentity(sc.m);
    const std::vector<float> q2 = MakeOrthogonal(sc.d, 300 + sc.d);
    const std::vector<float> q1 = MakeOrthogonal(sc.m, 400 + sc.m);
    ExpectNonSymmetric(q2, sc.d);
    ExpectNonSymmetric(q1, sc.m);
    const std::vector<float> q2_t = TransposeMatrix(q2, sc.d);
    const std::vector<float> q1_t = TransposeMatrix(q1, sc.m);

    for (int32_t rows : {1, 4, 128}) {
      std::mt19937 rng(600 + rows + sc.d);
      std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
      std::vector<uint16_t> x_bf16(static_cast<size_t>(rows) * dim);
      for (uint16_t& v : x_bf16) v = ref::FloatToBf16Bits(dist(rng));

      for (bool two_stage : {false, true}) {
        std::unique_ptr<nvinfer1::IPluginV3> p(
            CreateKroneckerRotationPlugin(sc.d, two_stage));
        ASSERT_NE(p, nullptr);

        // Identity rotation == x bit-for-bit.
        EXPECT_EQ(RunPlugin(p.get(), rows, dim, sc.d, x_bf16, id_q2,
                            two_stage ? &id_q1 : nullptr),
                  x_bf16);

        // Non-symmetric orthogonal rotation matches BF16 reference bit-exact.
        const std::vector<uint16_t> got = RunPlugin(
            p.get(), rows, dim, sc.d, x_bf16, q2, two_stage ? &q1 : nullptr);
        std::vector<uint16_t> expected = x_bf16;
        ref::RotateHiddenBf16AsLaunched(
            expected.data(), rows, dim, sc.d, q2.data(),
            two_stage ? q1.data() : nullptr, RotationFusedFromEnvironment());
        EXPECT_EQ(got, expected) << "rows=" << rows << " d=" << sc.d
                                 << " m=" << sc.m << " two_stage=" << two_stage;

        // Rotating a buffer in place gives the same bits.
        EXPECT_EQ(RunPlugin(p.get(), rows, dim, sc.d, x_bf16, q2,
                            two_stage ? &q1 : nullptr, /*in_place=*/true),
                  got)
            << "rows=" << rows << " d=" << sc.d << " m=" << sc.m
            << " two_stage=" << two_stage;

        // Transpose controls.
        EXPECT_NE(got, RunPlugin(p.get(), rows, dim, sc.d, x_bf16, q2_t,
                                 two_stage ? &q1 : nullptr));
        if (two_stage && sc.m > 1) {
          EXPECT_NE(got,
                    RunPlugin(p.get(), rows, dim, sc.d, x_bf16, q2, &q1_t));
        }
      }
    }
  }
}

TEST(KroneckerRotationPluginTest, CreatorRoundTripAndInvalidRejection) {
  EnsureMoePluginRegistered();
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaKroneckerRotation", "1",
                                      ""));
  ASSERT_NE(creator, nullptr);

  constexpr int32_t kD = 16;
  constexpr int32_t kM = 8;
  constexpr int32_t kDim = kD * kM;
  const std::vector<float> q2 = MakeOrthogonal(kD, 801);
  const std::vector<float> q1 = MakeOrthogonal(kM, 802);
  ExpectNonSymmetric(q2, kD);
  ExpectNonSymmetric(q1, kM);
  const std::vector<float> q2_t = TransposeMatrix(q2, kD);
  const std::vector<float> q1_t = TransposeMatrix(q1, kM);
  std::vector<uint16_t> x_bf16(kDim);
  for (int32_t i = 0; i < kDim; ++i) {
    x_bf16[i] = ref::FloatToBf16Bits(0.125f * static_cast<float>((i % 13) - 6));
  }

  for (bool two_stage : {false, true}) {
    std::unique_ptr<nvinfer1::IPluginV3> orig(
        CreateKroneckerRotationPlugin(kD, two_stage));
    ASSERT_NE(orig, nullptr);
    auto* rt = static_cast<nvinfer1::IPluginV3OneRuntime*>(
        orig->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
    const auto* fc = rt->getFieldsToSerialize();
    ASSERT_NE(fc, nullptr);
    EXPECT_EQ(fc->nbFields, 2);

    std::unique_ptr<nvinfer1::IPluginV3> restored(
        creator->createPlugin("krot", fc, nvinfer1::TensorRTPhase::kRUNTIME));
    ASSERT_NE(restored, nullptr);
    const std::vector<uint16_t> out_orig = RunPlugin(
        orig.get(), 1, kDim, kD, x_bf16, q2, two_stage ? &q1 : nullptr);
    const std::vector<uint16_t> out_restored = RunPlugin(
        restored.get(), 1, kDim, kD, x_bf16, q2, two_stage ? &q1 : nullptr);
    EXPECT_EQ(out_orig, out_restored);
    EXPECT_NE(out_restored, RunPlugin(restored.get(), 1, kDim, kD, x_bf16, q2_t,
                                      two_stage ? &q1 : nullptr));
    if (two_stage) {
      EXPECT_NE(out_restored,
                RunPlugin(restored.get(), 1, kDim, kD, x_bf16, q2, &q1_t));
    }
  }

  EXPECT_EQ(CreateKroneckerRotationPlugin(0, false), nullptr);
  EXPECT_EQ(CreateKroneckerRotationPlugin(-4, true), nullptr);
  EXPECT_EQ(CreateKroneckerRotationPlugin(4097, true), nullptr);
}

}  // namespace
}  // namespace litert::nvidia
