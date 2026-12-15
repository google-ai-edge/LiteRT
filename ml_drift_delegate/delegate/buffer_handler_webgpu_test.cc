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

#include "ml_drift_delegate/delegate/buffer_handler_webgpu.h"

#include <cstddef>
#include <cstdint>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "ml_drift/webgpu/environment.h"  // from @ml_drift
#include "ml_drift/webgpu/webgpu_headers.h"  // from @ml_drift
#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"

namespace litert::ml_drift {
namespace {

// Dawn's Null backend enforces a 512 MiB total device memory cap (with default
// maxBufferSize of 256 MiB and maxStorageBufferBindingSize of 128 MiB). Four
// 120 MiB buffers fit cleanly within those limits (480 MiB total), and the
// fifth allocation triggers wgpu::ErrorType::OutOfMemory.
constexpr size_t kNullBackendBufferBytes = 120ULL * 1024 * 1024;
constexpr int kNullBackendFillCount = 4;

LiteRtRankedTensorType MakeFloat32TensorType(int32_t width, int32_t channels) {
  LiteRtRankedTensorType type = {};
  type.element_type = kLiteRtElementTypeFloat32;
  type.layout.rank = 4;
  type.layout.dimensions[0] = 1;
  type.layout.dimensions[1] = 1;
  type.layout.dimensions[2] = width;
  type.layout.dimensions[3] = channels;
  type.layout.has_strides = false;
  return type;
}

LiteRtRankedTensorType MakeFloat32TextureType(int32_t height, int32_t width,
                                              int32_t channels) {
  LiteRtRankedTensorType type = {};
  type.element_type = kLiteRtElementTypeFloat32;
  type.layout.rank = 4;
  type.layout.dimensions[0] = 1;
  type.layout.dimensions[1] = height;
  type.layout.dimensions[2] = width;
  type.layout.dimensions[3] = channels;
  type.layout.has_strides = false;
  return type;
}

TEST(BufferHandlerWebGpuTest, CreateAndDestroyWebGpuMemorySucceeds) {
  ::ml_drift::webgpu::Environment env(wgpu::BackendType::Null);
  ASSERT_OK(env.Initialize({}));

  const LiteRtRankedTensorType tensor_type = MakeFloat32TensorType(16, 4);
  const size_t bytes = 16 * 4 * sizeof(float);
  HwMemoryInfoPtr memory_info = nullptr;
  ASSERT_EQ(LiteRtCreateWebGpuMemory(env.device().Get(), env.queue().Get(),
                                     &tensor_type,
                                     kLiteRtTensorBufferTypeWebGpuBuffer, bytes,
                                     bytes, &memory_info),
            kLiteRtStatusOk);
  ASSERT_NE(memory_info, nullptr);
  EXPECT_EQ(LiteRtClearWebGpuMemory(memory_info), kLiteRtStatusOk);
  EXPECT_EQ(LiteRtDestroyWebGpuMemory(memory_info), kLiteRtStatusOk);
}

TEST(BufferHandlerWebGpuTest,
     CreateWebGpuMemoryReturnsMemoryAllocationFailureOnOom) {
  ::ml_drift::webgpu::Environment env(wgpu::BackendType::Null);
  ASSERT_OK(env.Initialize({}));

  const LiteRtRankedTensorType tensor_type =
      MakeFloat32TensorType(1024, 30 * 1024);

  std::vector<HwMemoryInfoPtr> allocated;
  for (int i = 0; i < kNullBackendFillCount; ++i) {
    HwMemoryInfoPtr memory_info = nullptr;
    ASSERT_EQ(LiteRtCreateWebGpuMemory(
                  env.device().Get(), env.queue().Get(), &tensor_type,
                  kLiteRtTensorBufferTypeWebGpuBuffer, kNullBackendBufferBytes,
                  kNullBackendBufferBytes, &memory_info),
              kLiteRtStatusOk);
    ASSERT_NE(memory_info, nullptr);
    allocated.push_back(memory_info);
  }

  HwMemoryInfoPtr oom_memory_info = nullptr;
  EXPECT_EQ(LiteRtCreateWebGpuMemory(
                env.device().Get(), env.queue().Get(), &tensor_type,
                kLiteRtTensorBufferTypeWebGpuBuffer, kNullBackendBufferBytes,
                kNullBackendBufferBytes, &oom_memory_info),
            kLiteRtStatusErrorMemoryAllocationFailure);
  EXPECT_EQ(oom_memory_info, nullptr);

  // Destroying an existing buffer reclaims device memory so a subsequent
  // allocation succeeds.
  ASSERT_EQ(LiteRtDestroyWebGpuMemory(allocated.back()), kLiteRtStatusOk);
  allocated.pop_back();

  HwMemoryInfoPtr recovered_memory_info = nullptr;
  EXPECT_EQ(LiteRtCreateWebGpuMemory(
                env.device().Get(), env.queue().Get(), &tensor_type,
                kLiteRtTensorBufferTypeWebGpuBuffer, kNullBackendBufferBytes,
                kNullBackendBufferBytes, &recovered_memory_info),
            kLiteRtStatusOk);
  ASSERT_NE(recovered_memory_info, nullptr);
  allocated.push_back(recovered_memory_info);

  for (HwMemoryInfoPtr memory_info : allocated) {
    EXPECT_EQ(LiteRtDestroyWebGpuMemory(memory_info), kLiteRtStatusOk);
  }
}

TEST(BufferHandlerWebGpuTest,
     CreateWebGpuMemoryReturnsInvalidArgumentOnValidationError) {
  ::ml_drift::webgpu::Environment env(wgpu::BackendType::Null);
  ASSERT_OK(env.Initialize({}));

  // 300 MiB exceeds Dawn Null's default maxBufferSize (256 MiB), triggering a
  // WebGPU validation error.
  const LiteRtRankedTensorType oversized_type =
      MakeFloat32TensorType(1024, 75 * 1024);
  constexpr size_t kOversizedBytes = 300ULL * 1024 * 1024;
  HwMemoryInfoPtr memory_info = nullptr;
  EXPECT_EQ(LiteRtCreateWebGpuMemory(
                env.device().Get(), env.queue().Get(), &oversized_type,
                kLiteRtTensorBufferTypeWebGpuBuffer, kOversizedBytes,
                kOversizedBytes, &memory_info),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(memory_info, nullptr);
}

TEST(BufferHandlerWebGpuTest,
     CreateWebGpuMemoryReturnsRuntimeFailureOnLostDevice) {
  ::ml_drift::webgpu::Environment env(wgpu::BackendType::Null);
  ASSERT_OK(env.Initialize({}));

  env.device().Destroy();

  const LiteRtRankedTensorType tensor_type = MakeFloat32TensorType(16, 4);
  const size_t bytes = 16 * 4 * sizeof(float);
  HwMemoryInfoPtr memory_info = nullptr;
  EXPECT_EQ(LiteRtCreateWebGpuMemory(env.device().Get(), env.queue().Get(),
                                     &tensor_type,
                                     kLiteRtTensorBufferTypeWebGpuBuffer, bytes,
                                     bytes, &memory_info),
            kLiteRtStatusErrorRuntimeFailure);
  EXPECT_EQ(memory_info, nullptr);
}

TEST(BufferHandlerWebGpuTest,
     ClearWebGpuMemoryTextureReturnsMemoryAllocationFailureOnOom) {
  ::ml_drift::webgpu::Environment env(wgpu::BackendType::Null);
  ASSERT_OK(env.Initialize({}));

  // Create a 64 MiB texture (2048 x 2048 x 4 floats).
  const LiteRtRankedTensorType texture_type =
      MakeFloat32TextureType(2048, 2048, 4);
  constexpr size_t kTextureBytes = 2048ULL * 2048 * 4 * sizeof(float);
  HwMemoryInfoPtr texture_info = nullptr;
  ASSERT_EQ(LiteRtCreateWebGpuMemory(
                env.device().Get(), env.queue().Get(), &texture_type,
                kLiteRtTensorBufferTypeWebGpuTexture, kTextureBytes,
                kTextureBytes, &texture_info),
            kLiteRtStatusOk);
  ASSERT_NE(texture_info, nullptr);

  // Fill 480 MiB of Dawn Null's 512 MiB buffer budget so the 64 MiB temporary
  // buffer allocated by LiteRtClearWebGpuMemory hits OutOfMemory.
  const LiteRtRankedTensorType filler_type =
      MakeFloat32TensorType(1024, 30 * 1024);
  std::vector<HwMemoryInfoPtr> fillers;
  for (int i = 0; i < kNullBackendFillCount; ++i) {
    HwMemoryInfoPtr filler = nullptr;
    ASSERT_EQ(LiteRtCreateWebGpuMemory(
                  env.device().Get(), env.queue().Get(), &filler_type,
                  kLiteRtTensorBufferTypeWebGpuBuffer, kNullBackendBufferBytes,
                  kNullBackendBufferBytes, &filler),
              kLiteRtStatusOk);
    fillers.push_back(filler);
  }

  EXPECT_EQ(LiteRtClearWebGpuMemory(texture_info),
            kLiteRtStatusErrorMemoryAllocationFailure);

  for (HwMemoryInfoPtr filler : fillers) {
    EXPECT_EQ(LiteRtDestroyWebGpuMemory(filler), kLiteRtStatusOk);
  }
  EXPECT_EQ(LiteRtClearWebGpuMemory(texture_info), kLiteRtStatusOk);
  EXPECT_EQ(LiteRtDestroyWebGpuMemory(texture_info), kLiteRtStatusOk);
}

TEST(BufferHandlerWebGpuTest, CreateWebGpuMemoryValidatesNullArguments) {
  ::ml_drift::webgpu::Environment env(wgpu::BackendType::Null);
  ASSERT_OK(env.Initialize({}));

  const LiteRtRankedTensorType tensor_type = MakeFloat32TensorType(4, 4);
  const size_t bytes = 4 * 4 * sizeof(float);
  HwMemoryInfoPtr memory_info = nullptr;

  EXPECT_EQ(LiteRtCreateWebGpuMemory(nullptr, env.queue().Get(), &tensor_type,
                                     kLiteRtTensorBufferTypeWebGpuBuffer, bytes,
                                     bytes, &memory_info),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(
      LiteRtCreateWebGpuMemory(env.device().Get(), env.queue().Get(), nullptr,
                               kLiteRtTensorBufferTypeWebGpuBuffer, bytes,
                               bytes, &memory_info),
      kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LiteRtCreateWebGpuMemory(
                env.device().Get(), env.queue().Get(), &tensor_type,
                kLiteRtTensorBufferTypeWebGpuBuffer, bytes, bytes, nullptr),
            kLiteRtStatusErrorInvalidArgument);
}

TEST(BufferHandlerWebGpuTest, ImportWebGpuMemoryValidatesNullArguments) {
  ::ml_drift::webgpu::Environment env(wgpu::BackendType::Null);
  ASSERT_OK(env.Initialize({}));

  const LiteRtRankedTensorType tensor_type = MakeFloat32TensorType(4, 4);
  const size_t bytes = 4 * 4 * sizeof(float);
  HwMemoryInfoPtr memory_info = nullptr;

  wgpu::BufferDescriptor desc = {
      .usage = wgpu::BufferUsage::Storage,
      .size = bytes,
  };
  wgpu::Buffer buf = env.device().CreateBuffer(&desc);

  EXPECT_EQ(LiteRtImportWebGpuMemory(nullptr, env.queue().Get(), &tensor_type,
                                     kLiteRtTensorBufferTypeWebGpuBuffer,
                                     buf.Get(), bytes, bytes, &memory_info),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(
      LiteRtImportWebGpuMemory(env.device().Get(), env.queue().Get(), nullptr,
                               kLiteRtTensorBufferTypeWebGpuBuffer, buf.Get(),
                               bytes, bytes, &memory_info),
      kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LiteRtImportWebGpuMemory(env.device().Get(), env.queue().Get(),
                                     &tensor_type,
                                     kLiteRtTensorBufferTypeWebGpuBuffer,
                                     nullptr, bytes, bytes, &memory_info),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LiteRtImportWebGpuMemory(env.device().Get(), env.queue().Get(),
                                     &tensor_type,
                                     kLiteRtTensorBufferTypeWebGpuBuffer,
                                     buf.Get(), bytes, bytes, nullptr),
            kLiteRtStatusErrorInvalidArgument);
}

TEST(BufferHandlerWebGpuTest,
     ImportAndDestroyWebGpuMemoryDoesNotDestroyCallerBuffer) {
  ::ml_drift::webgpu::Environment env(wgpu::BackendType::Null);
  ASSERT_OK(env.Initialize({}));

  const LiteRtRankedTensorType tensor_type = MakeFloat32TensorType(4, 4);
  const size_t bytes = 4 * 4 * sizeof(float);
  wgpu::BufferDescriptor desc = {
      .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst,
      .size = bytes,
  };
  wgpu::Buffer buf = env.device().CreateBuffer(&desc);
  ASSERT_TRUE(buf);

  HwMemoryInfoPtr memory_info = nullptr;
  ASSERT_EQ(LiteRtImportWebGpuMemory(env.device().Get(), env.queue().Get(),
                                     &tensor_type,
                                     kLiteRtTensorBufferTypeWebGpuBuffer,
                                     buf.Get(), bytes, bytes, &memory_info),
            kLiteRtStatusOk);
  ASSERT_NE(memory_info, nullptr);
  EXPECT_EQ(LiteRtDestroyWebGpuMemory(memory_info), kLiteRtStatusOk);

  // Destroying an imported (non-owned) memory handle must leave the caller's
  // WebGPU buffer usable.
  EXPECT_EQ(buf.GetSize(), bytes);
}

}  // namespace
}  // namespace litert::ml_drift
