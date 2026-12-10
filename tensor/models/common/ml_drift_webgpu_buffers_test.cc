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

#include "webgpu/webgpu.h"  // from @dawn
#include "tensor/models/common/ml_drift_webgpu_buffers.h"

#include <array>
#include <cstdint>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "ml_drift/webgpu/environment.h"  // from @ml_drift
#include "ml_drift/webgpu/webgpu_api_util.h"  // from @ml_drift
#include "ml_drift/webgpu/webgpu_headers.h"  // from @ml_drift

namespace litert::tensor::models::common::ml_drift_webgpu_internal {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;

constexpr wgpu::BufferUsage kStorage =
    wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;

// Dawn's Null backend: no GPU needed, enforces the WebGPU limits and a
// 512 MiB device memory cap.
class MlDriftWebGpuBuffersTest : public ::testing::Test {
 protected:
  void SetUp() override { ASSERT_OK(env_.Initialize({})); }

  ml_drift::webgpu::Environment env_{wgpu::BackendType::Null};
};

TEST_F(MlDriftWebGpuBuffersTest, ReplaceBuffersCreatesEveryBuffer) {
  wgpu::Buffer a;
  wgpu::Buffer b;
  ASSERT_OK(ReplaceBuffers(env_, {{kStorage, 6}, {kStorage, 0}}, {&a, &b}));
  ASSERT_TRUE(a);
  ASSERT_TRUE(b);
  EXPECT_EQ(a.GetSize(), 8);
  EXPECT_EQ(b.GetSize(), 4);
  EXPECT_EQ(env_.GetDeviceUnhandledErrorsTotalCount(), 0);
}

TEST_F(MlDriftWebGpuBuffersTest, ReplaceBuffersAboveTheMaxSizeKeepsTargets) {
  wgpu::Buffer a;
  wgpu::Buffer b;
  ASSERT_OK(ReplaceBuffers(env_, {{kStorage, 64}, {kStorage, 64}}, {&a, &b}));
  const WGPUBuffer old_a = a.Get();
  const WGPUBuffer old_b = b.Get();

  const uint64_t max_size = env_.GetInfo().GetMaxBufferSize();
  ASSERT_GT(max_size, 0);
  EXPECT_THAT(
      ReplaceBuffers(env_, {{kStorage, 64}, {kStorage, max_size + 4}},
                     {&a, &b}),
      StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_EQ(a.Get(), old_a);
  EXPECT_EQ(b.Get(), old_b);
  // Rejected before creating anything.
  EXPECT_EQ(env_.GetDeviceUnhandledErrorsTotalCount(), 0);

  // The kept buffers are still valid.
  const std::array<uint32_t, 4> data = {1, 2, 3, 4};
  env_.queue().WriteBuffer(a, 0, data.data(), sizeof(data));
  EXPECT_EQ(a.GetSize(), 64);
  EXPECT_EQ(env_.GetDeviceUnhandledErrorsTotalCount(), 0);
}

TEST_F(MlDriftWebGpuBuffersTest, ReplaceBuffersOutOfMemoryKeepsTargets) {
  wgpu::Buffer kept;
  ASSERT_OK(ReplaceBuffers(env_, {{kStorage, 64}}, {&kept}));
  const WGPUBuffer old_kept = kept.Get();

  // Five 120 MiB buffers each fit the Null backend's 128 MiB
  // maxStorageBufferBindingSize but not its 512 MiB device memory cap.
  constexpr uint64_t kSize = uint64_t{120} << 20;
  ASSERT_LE(kSize, env_.GetInfo().GetMaxBufferSize());
  std::array<wgpu::Buffer, 5> big;
  EXPECT_THAT(ReplaceBuffers(env_,
                             {{kStorage, kSize},
                              {kStorage, kSize},
                              {kStorage, kSize},
                              {kStorage, kSize},
                              {kStorage, kSize}},
                             {&big[0], &big[1], &big[2], &big[3], &big[4]}),
              StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_GT(env_.GetDeviceUnhandledErrorsOutOfMemoryCount(), 0);
  for (const wgpu::Buffer& buffer : big) EXPECT_FALSE(buffer);
  EXPECT_EQ(kept.Get(), old_kept);

  // The partially created buffers were released: the memory is available.
  wgpu::Buffer again;
  EXPECT_THAT(ReplaceBuffers(env_, {{kStorage, kSize}}, {&again}), IsOk());
  EXPECT_TRUE(again);
}

TEST_F(MlDriftWebGpuBuffersTest, MakeBindGroupReportsDeviceErrors) {
  const wgpu::ShaderModule module = ml_drift::webgpu::CreateComputeShaderModule(
      env_.device(),
      "@group(0) @binding(0) var<storage, read_write> data: array<u32>;\n"
      "@compute @workgroup_size(1) fn main() { data[0] = 1u; }\n");
  ASSERT_TRUE(module);
  wgpu::ComputePipelineDescriptor pipeline_desc;
  pipeline_desc.compute.module = module;
  pipeline_desc.compute.entryPoint = "main";
  const wgpu::ComputePipeline pipeline =
      env_.device().CreateComputePipeline(&pipeline_desc);
  ASSERT_TRUE(pipeline);
  ASSERT_EQ(env_.GetDeviceUnhandledErrorsTotalCount(), 0);

  ASSERT_OK_AND_ASSIGN(const wgpu::Buffer buffer,
                       CreateCheckedBuffer(env_, {kStorage, 16}));
  EXPECT_THAT(MakeBindGroup(env_, pipeline, {buffer}), IsOk());
  EXPECT_THAT(MakeBindGroup(env_, pipeline, {wgpu::Buffer()}),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  // Native Dawn returns a non-null error bind group for a layout mismatch.
  EXPECT_THAT(MakeBindGroup(env_, pipeline, {buffer, buffer}),
              StatusIs(absl::StatusCode::kInternal));
  EXPECT_GT(env_.GetDeviceUnhandledErrorsTotalCount(), 0);
}

}  // namespace
}  // namespace litert::tensor::models::common::ml_drift_webgpu_internal
