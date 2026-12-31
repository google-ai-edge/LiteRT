// Copyright 2024 Google LLC.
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

#include "litert/c/litert_tensor_buffer.h"

#include <array>  // NOLINT
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>  // NOLINT: Need when ANDROID_API_LEVEL >= 26
#include "litert/c/internal/litert_tensor_buffer_registry.h"  // NOLINT: Required for custom tensor buffer tests.
#include "litert/c/litert_any.h"  // NOLINT
#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_environment_options.h"  // NOLINT
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_platform_support.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_any.h"  // NOLINT
#include "litert/cc/litert_layout.h"
#include "litert/runtime/event.h"
#include "litert/test/matchers.h"

#if LITERT_CUSTOM_TENSOR_BUFFER_TEST

#if LITERT_HAS_WEBGPU_SUPPORT
#include "ml_drift/webgpu/environment.h"  // from @ml_drift
#include "ml_drift/webgpu/webgpu_headers.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/buffer_handler_webgpu.h"
#endif  // LITERT_HAS_WEBGPU_SUPPORT

#if LITERT_HAS_VULKAN_SUPPORT
#include <memory>

#include "ml_drift_delegate/delegate/buffer_handler_vulkan.h"
#include "ml_drift_delegate/delegate/shared_vulkan_env.h"
#endif  // LITERT_HAS_VULKAN_SUPPORT
#endif  // LITERT_CUSTOM_TENSOR_BUFFER_TEST

namespace {
constexpr const float kTensorData[] = {10, 20, 30, 40};

constexpr const int32_t kTensorDimensions[] = {sizeof(kTensorData) /
                                               sizeof(kTensorData[0])};

constexpr const LiteRtRankedTensorType kTensorType = {
    /*.element_type=*/kLiteRtElementTypeFloat32,
    ::litert::BuildLayout(kTensorDimensions)};

// A host-memory backed custom buffer type, used to test
// LiteRtCreateTensorBufferFromCustomHandle without vendor hardware. Its custom
// handle (`memory_handle`) is the data pointer for both created and imported
// buffers, so the handle returned by
// LiteRtGetTensorBufferCustomTensorBufferHandle is what `import_func` accepts.
// Buffers created through `create_func` own their memory; buffers created
// through `import_func` don't.
struct FakeHostMemoryInfo : HwMemoryInfo {
  void* data;
  bool owns_data;
};

LiteRtStatus CreateFakeHostMemory(LiteRtGpuDeviceId device_id,
                                  LiteRtGpuQueueId queue_id,
                                  const LiteRtRankedTensorType* tensor_type,
                                  LiteRtTensorBufferType buffer_type,
                                  size_t bytes, size_t packed_bytes,
                                  HwMemoryInfoPtr* hw_memory_info) {
  auto* info = new FakeHostMemoryInfo();
  info->data = std::calloc(bytes, 1);
  info->owns_data = true;
  info->memory_handle = info->data;
  *hw_memory_info = info;
  return kLiteRtStatusOk;
}

LiteRtStatus ImportFakeHostMemory(LiteRtGpuDeviceId device_id,
                                  LiteRtGpuQueueId queue_id,
                                  const LiteRtRankedTensorType* tensor_type,
                                  LiteRtTensorBufferType buffer_type,
                                  HwMemoryHandle hw_buffer_handle,
                                  size_t bytes, size_t packed_bytes,
                                  HwMemoryInfoPtr* hw_memory_info) {
  if (hw_buffer_handle == nullptr || packed_bytes > bytes) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto* info = new FakeHostMemoryInfo();
  info->data = hw_buffer_handle;
  info->owns_data = false;
  info->memory_handle = hw_buffer_handle;
  *hw_memory_info = info;
  return kLiteRtStatusOk;
}

LiteRtStatus DestroyFakeHostMemory(HwMemoryInfoPtr hw_memory_info) {
  auto* info = static_cast<FakeHostMemoryInfo*>(hw_memory_info);
  if (info->owns_data) {
    std::free(info->data);
  }
  delete info;
  return kLiteRtStatusOk;
}

LiteRtStatus LockFakeHostMemory(HwMemoryInfoPtr hw_memory_info,
                                LiteRtTensorBufferLockMode mode,
                                void** host_memory_ptr) {
  *host_memory_ptr = static_cast<FakeHostMemoryInfo*>(hw_memory_info)->data;
  return kLiteRtStatusOk;
}

LiteRtStatus UnlockFakeHostMemory(HwMemoryInfoPtr hw_memory_info) {
  return kLiteRtStatusOk;
}

constexpr auto kFakeBufferType = kLiteRtTensorBufferTypeUserCustomBuffer;

LiteRtStatus RegisterFakeHostMemory(LiteRtEnvironment env,
                                    ImportCustomTensorBuffer import_func) {
  return LiteRtRegisterTensorBufferHandlers(
      env, kFakeBufferType, CreateFakeHostMemory, DestroyFakeHostMemory,
      LockFakeHostMemory, UnlockFakeHostMemory, /*clear_func=*/nullptr,
      import_func, kLiteRtEnvOptionTagNull, kLiteRtEnvOptionTagNull);
}

}  // namespace

TEST(TensorBuffer, HostMemory) {
  constexpr auto kTensorBufferType = kLiteRtTensorBufferTypeHostMemory;

  LiteRtEnvironment env;
  LITERT_ASSERT_OK(
      LiteRtCreateEnvironment(/*num_options=*/0, /*options=*/nullptr, &env));

  LiteRtTensorBuffer tensor_buffer;
  ASSERT_EQ(
      LiteRtCreateManagedTensorBuffer(env, kTensorBufferType, &kTensorType,
                                      sizeof(kTensorData), &tensor_buffer),
      kLiteRtStatusOk);

  LiteRtTensorBufferType buffer_type;
  ASSERT_EQ(LiteRtGetTensorBufferType(tensor_buffer, &buffer_type),
            kLiteRtStatusOk);
  ASSERT_EQ(buffer_type, kTensorBufferType);

  LiteRtRankedTensorType tensor_type;
  ASSERT_EQ(LiteRtGetTensorBufferTensorType(tensor_buffer, &tensor_type),
            kLiteRtStatusOk);
  ASSERT_EQ(tensor_type.element_type, kLiteRtElementTypeFloat32);
  ASSERT_EQ(tensor_type.layout.rank, 1);
  ASSERT_EQ(tensor_type.layout.dimensions[0], kTensorType.layout.dimensions[0]);
  ASSERT_EQ(tensor_type.layout.has_strides, false);

  size_t size;
  ASSERT_EQ(LiteRtGetTensorBufferSize(tensor_buffer, &size), kLiteRtStatusOk);
  ASSERT_EQ(size, sizeof(kTensorData));

  size_t offset;
  ASSERT_EQ(LiteRtGetTensorBufferOffset(tensor_buffer, &offset),
            kLiteRtStatusOk);
  ASSERT_EQ(offset, 0);

  void* host_mem_addr;
  ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                   kLiteRtTensorBufferLockModeWrite),
            kLiteRtStatusOk);
  std::memcpy(host_mem_addr, kTensorData, sizeof(kTensorData));
  ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);

  ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                   kLiteRtTensorBufferLockModeRead),
            kLiteRtStatusOk);
  ASSERT_EQ(std::memcmp(host_mem_addr, kTensorData, sizeof(kTensorData)), 0);
  ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);

  ASSERT_EQ(LiteRtClearTensorBuffer(tensor_buffer), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                   kLiteRtTensorBufferLockModeRead),
            kLiteRtStatusOk);
  std::vector<uint8_t> zero_data(sizeof(kTensorData), 0);
  ASSERT_EQ(std::memcmp(host_mem_addr, zero_data.data(), zero_data.size()), 0);
  ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);

  LiteRtDestroyTensorBuffer(tensor_buffer);
  LiteRtDestroyEnvironment(env);
}

TEST(TensorBuffer, CreateFromCustomHandleWrapsMemoryWithoutCopy) {
  LiteRtEnvironment env;
  LITERT_ASSERT_OK(
      LiteRtCreateEnvironment(/*num_options=*/0, /*options=*/nullptr, &env));
  LITERT_ASSERT_OK(RegisterFakeHostMemory(env, ImportFakeHostMemory));

  float data[] = {10, 20, 30, 40};
  LiteRtTensorBuffer tensor_buffer;
  LITERT_ASSERT_OK(LiteRtCreateTensorBufferFromCustomHandle(
      env, &kTensorType, kFakeBufferType, data, sizeof(data), &tensor_buffer));

  LiteRtTensorBufferType buffer_type;
  LITERT_ASSERT_OK(LiteRtGetTensorBufferType(tensor_buffer, &buffer_type));
  EXPECT_EQ(buffer_type, kFakeBufferType);
  size_t size;
  LITERT_ASSERT_OK(LiteRtGetTensorBufferSize(tensor_buffer, &size));
  EXPECT_EQ(size, sizeof(data));

  // Locking returns the wrapped memory itself, and writes go to it.
  void* host_mem_addr;
  LITERT_ASSERT_OK(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                          kLiteRtTensorBufferLockModeWrite));
  EXPECT_EQ(host_mem_addr, data);
  static_cast<float*>(host_mem_addr)[0] = 99;
  LITERT_ASSERT_OK(LiteRtUnlockTensorBuffer(tensor_buffer));
  EXPECT_EQ(data[0], 99);

  // Destroying the buffer must not free the caller's memory.
  LiteRtDestroyTensorBuffer(tensor_buffer);
  EXPECT_EQ(data[3], 40);
  LiteRtDestroyEnvironment(env);
}

TEST(TensorBuffer, CreateFromCustomHandleAliasesLargerBuffer) {
  LiteRtEnvironment env;
  LITERT_ASSERT_OK(
      LiteRtCreateEnvironment(/*num_options=*/0, /*options=*/nullptr, &env));
  LITERT_ASSERT_OK(RegisterFakeHostMemory(env, ImportFakeHostMemory));

  // A managed custom buffer twice the size of kTensorType, like the KV cache
  // allocated for the largest context size.
  constexpr int32_t kLargeDimensions[] = {2 * kTensorDimensions[0]};
  constexpr LiteRtRankedTensorType kLargeTensorType = {
      kLiteRtElementTypeFloat32, ::litert::BuildLayout(kLargeDimensions)};
  constexpr size_t kLargeSize = 2 * sizeof(kTensorData);
  LiteRtTensorBuffer large_buffer;
  LITERT_ASSERT_OK(LiteRtCreateManagedTensorBuffer(
      env, kFakeBufferType, &kLargeTensorType, kLargeSize, &large_buffer));

  void* large_data;
  LITERT_ASSERT_OK(LiteRtLockTensorBuffer(large_buffer, &large_data,
                                          kLiteRtTensorBufferLockModeRead));
  LITERT_ASSERT_OK(LiteRtUnlockTensorBuffer(large_buffer));

  // Create a smaller view of the same type from the large buffer's own custom
  // handle (getter and creator use the same handle).
  HwMemoryHandle large_handle;
  LITERT_ASSERT_OK(LiteRtGetTensorBufferCustomTensorBufferHandle(
      large_buffer, &large_handle));
  LiteRtTensorBuffer alias_buffer;
  LITERT_ASSERT_OK(LiteRtCreateTensorBufferFromCustomHandle(
      env, &kTensorType, kFakeBufferType, large_handle, sizeof(kTensorData),
      &alias_buffer));

  void* alias_data;
  LITERT_ASSERT_OK(LiteRtLockTensorBuffer(alias_buffer, &alias_data,
                                          kLiteRtTensorBufferLockModeWrite));
  EXPECT_EQ(alias_data, large_data);
  std::memcpy(alias_data, kTensorData, sizeof(kTensorData));
  LITERT_ASSERT_OK(LiteRtUnlockTensorBuffer(alias_buffer));

  // The alias is destroyed first; the large buffer still owns its memory and
  // sees the data written through the alias.
  LiteRtDestroyTensorBuffer(alias_buffer);
  LITERT_ASSERT_OK(LiteRtLockTensorBuffer(large_buffer, &large_data,
                                          kLiteRtTensorBufferLockModeRead));
  EXPECT_EQ(std::memcmp(large_data, kTensorData, sizeof(kTensorData)), 0);
  LITERT_ASSERT_OK(LiteRtUnlockTensorBuffer(large_buffer));

  LiteRtDestroyTensorBuffer(large_buffer);
  LiteRtDestroyEnvironment(env);
}

TEST(TensorBuffer, CreateFromCustomHandleRequiresImportHandler) {
  LiteRtEnvironment env;
  LITERT_ASSERT_OK(
      LiteRtCreateEnvironment(/*num_options=*/0, /*options=*/nullptr, &env));
  LITERT_ASSERT_OK(RegisterFakeHostMemory(env, /*import_func=*/nullptr));

  float data[] = {10, 20, 30, 40};
  LiteRtTensorBuffer tensor_buffer;
  EXPECT_EQ(LiteRtCreateTensorBufferFromCustomHandle(
                env, &kTensorType, kFakeBufferType, data, sizeof(data),
                &tensor_buffer),
            kLiteRtStatusErrorInvalidArgument);
  LiteRtDestroyEnvironment(env);
}

TEST(TensorBuffer, CreateFromCustomHandleRejectsNullArguments) {
  LiteRtEnvironment env;
  LITERT_ASSERT_OK(
      LiteRtCreateEnvironment(/*num_options=*/0, /*options=*/nullptr, &env));
  LITERT_ASSERT_OK(RegisterFakeHostMemory(env, ImportFakeHostMemory));

  float data[] = {10, 20, 30, 40};
  LiteRtTensorBuffer tensor_buffer;
  EXPECT_EQ(LiteRtCreateTensorBufferFromCustomHandle(
                env, /*tensor_type=*/nullptr, kFakeBufferType, data,
                sizeof(data), &tensor_buffer),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LiteRtCreateTensorBufferFromCustomHandle(
                env, &kTensorType, kFakeBufferType, data, sizeof(data),
                /*buffer=*/nullptr),
            kLiteRtStatusErrorInvalidArgument);
  LiteRtDestroyEnvironment(env);
}

TEST(TensorBuffer, EmptyScalarBuffer) {
  constexpr const int32_t kEmptyDimensions[] = {0};
  constexpr const LiteRtRankedTensorType kEmptyTensorType = {
      kLiteRtElementTypeFloat32,
      ::litert::BuildLayout(kEmptyDimensions)};

  LiteRtEnvironment env;
  LITERT_ASSERT_OK(
      LiteRtCreateEnvironment(/*num_options=*/0, /*options=*/nullptr, &env));

  LiteRtTensorBuffer tensor_buffer;
  ASSERT_EQ(
      LiteRtCreateManagedTensorBuffer(env, kLiteRtTensorBufferTypeHostMemory,
                                      &kEmptyTensorType,
                                      /*buffer_size=*/0, &tensor_buffer),
      kLiteRtStatusOk);

  LiteRtTensorBufferType buffer_type;
  ASSERT_EQ(LiteRtGetTensorBufferType(tensor_buffer, &buffer_type),
            kLiteRtStatusOk);
  ASSERT_EQ(buffer_type, kLiteRtTensorBufferTypeHostMemory);

  LiteRtRankedTensorType tensor_type;
  ASSERT_EQ(LiteRtGetTensorBufferTensorType(tensor_buffer, &tensor_type),
            kLiteRtStatusOk);
  ASSERT_EQ(tensor_type.element_type, kLiteRtElementTypeFloat32);
  ASSERT_EQ(tensor_type.layout.rank, 1);
  ASSERT_EQ(tensor_type.layout.dimensions[0], 0);

  LiteRtDestroyTensorBuffer(tensor_buffer);
  LiteRtDestroyEnvironment(env);
}

TEST(TensorBuffer, DestroyNullIsNoOp) { LiteRtDestroyTensorBuffer(nullptr); }

TEST(TensorBuffer, Ahwb) {
  if (!LiteRtHasAhwbSupport()) {
    GTEST_SKIP() << "AHardwareBuffers are not supported on this platform; "
                    "skipping the test";
  }

  LiteRtEnvironment env;
  LITERT_ASSERT_OK(
      LiteRtCreateEnvironment(/*num_options=*/0, /*options=*/nullptr, &env));
  constexpr auto kTensorBufferType = kLiteRtTensorBufferTypeAhwb;

  LiteRtTensorBuffer tensor_buffer;
  ASSERT_EQ(
      LiteRtCreateManagedTensorBuffer(env, kTensorBufferType, &kTensorType,
                                      sizeof(kTensorData), &tensor_buffer),
      kLiteRtStatusOk);

  LiteRtTensorBufferType buffer_type;
  ASSERT_EQ(LiteRtGetTensorBufferType(tensor_buffer, &buffer_type),
            kLiteRtStatusOk);
  ASSERT_EQ(buffer_type, kTensorBufferType);

  LiteRtRankedTensorType tensor_type;
  ASSERT_EQ(LiteRtGetTensorBufferTensorType(tensor_buffer, &tensor_type),
            kLiteRtStatusOk);
  ASSERT_EQ(tensor_type.element_type, kLiteRtElementTypeFloat32);
  ASSERT_EQ(tensor_type.layout.rank, 1);
  ASSERT_EQ(tensor_type.layout.dimensions[0], kTensorType.layout.dimensions[0]);
  ASSERT_EQ(tensor_type.layout.has_strides, false);

  size_t size;
  ASSERT_EQ(LiteRtGetTensorBufferSize(tensor_buffer, &size), kLiteRtStatusOk);
  ASSERT_EQ(size, sizeof(kTensorData));

  size_t offset;
  ASSERT_EQ(LiteRtGetTensorBufferOffset(tensor_buffer, &offset),
            kLiteRtStatusOk);
  ASSERT_EQ(offset, 0);

  void* host_mem_addr;
  ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                   kLiteRtTensorBufferLockModeWrite),
            kLiteRtStatusOk);
  std::memcpy(host_mem_addr, kTensorData, sizeof(kTensorData));
  ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);

  ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                   kLiteRtTensorBufferLockModeRead),
            kLiteRtStatusOk);
  ASSERT_EQ(std::memcmp(host_mem_addr, kTensorData, sizeof(kTensorData)), 0);
  ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);

  LiteRtDestroyTensorBuffer(tensor_buffer);
  LiteRtDestroyEnvironment(env);
}

TEST(TensorBuffer, Ion) {
  if (!LiteRtHasIonSupport()) {
    GTEST_SKIP()
        << "ION buffers are not supported on this platform; skipping the test";
  }

  LiteRtEnvironment env;
  LITERT_ASSERT_OK(
      LiteRtCreateEnvironment(/*num_options=*/0, /*options=*/nullptr, &env));
  constexpr auto kTensorBufferType = kLiteRtTensorBufferTypeIon;

  LiteRtTensorBuffer tensor_buffer;
  ASSERT_EQ(
      LiteRtCreateManagedTensorBuffer(env, kTensorBufferType, &kTensorType,
                                      sizeof(kTensorData), &tensor_buffer),
      kLiteRtStatusOk);

  LiteRtTensorBufferType buffer_type;
  ASSERT_EQ(LiteRtGetTensorBufferType(tensor_buffer, &buffer_type),
            kLiteRtStatusOk);
  ASSERT_EQ(buffer_type, kTensorBufferType);

  LiteRtRankedTensorType tensor_type;
  ASSERT_EQ(LiteRtGetTensorBufferTensorType(tensor_buffer, &tensor_type),
            kLiteRtStatusOk);
  ASSERT_EQ(tensor_type.element_type, kLiteRtElementTypeFloat32);
  ASSERT_EQ(tensor_type.layout.rank, 1);
  ASSERT_EQ(tensor_type.layout.dimensions[0], kTensorType.layout.dimensions[0]);
  ASSERT_EQ(tensor_type.layout.has_strides, false);

  size_t size;
  ASSERT_EQ(LiteRtGetTensorBufferSize(tensor_buffer, &size), kLiteRtStatusOk);
  ASSERT_EQ(size, sizeof(kTensorData));

  size_t offset;
  ASSERT_EQ(LiteRtGetTensorBufferOffset(tensor_buffer, &offset),
            kLiteRtStatusOk);
  ASSERT_EQ(offset, 0);

  void* host_mem_addr;
  ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                   kLiteRtTensorBufferLockModeWrite),
            kLiteRtStatusOk);
  std::memcpy(host_mem_addr, kTensorData, sizeof(kTensorData));
  ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);

  ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                   kLiteRtTensorBufferLockModeRead),
            kLiteRtStatusOk);
  ASSERT_EQ(std::memcmp(host_mem_addr, kTensorData, sizeof(kTensorData)), 0);
  ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);

  LiteRtDestroyTensorBuffer(tensor_buffer);
  LiteRtDestroyEnvironment(env);
}

TEST(TensorBuffer, DmaBuf) {
  if (!LiteRtHasDmaBufSupport()) {
    GTEST_SKIP()
        << "DMA-BUF buffers are not supported on this platform; skipping "
           "the test";
  }

  LiteRtEnvironment env;
  LITERT_ASSERT_OK(
      LiteRtCreateEnvironment(/*num_options=*/0, /*options=*/nullptr, &env));
  constexpr auto kTensorBufferType = kLiteRtTensorBufferTypeDmaBuf;

  LiteRtTensorBuffer tensor_buffer;
  ASSERT_EQ(
      LiteRtCreateManagedTensorBuffer(env, kTensorBufferType, &kTensorType,
                                      sizeof(kTensorData), &tensor_buffer),
      kLiteRtStatusOk);

  LiteRtTensorBufferType buffer_type;
  ASSERT_EQ(LiteRtGetTensorBufferType(tensor_buffer, &buffer_type),
            kLiteRtStatusOk);
  ASSERT_EQ(buffer_type, kTensorBufferType);

  LiteRtRankedTensorType tensor_type;
  ASSERT_EQ(LiteRtGetTensorBufferTensorType(tensor_buffer, &tensor_type),
            kLiteRtStatusOk);
  ASSERT_EQ(tensor_type.element_type, kLiteRtElementTypeFloat32);
  ASSERT_EQ(tensor_type.layout.rank, 1);
  ASSERT_EQ(tensor_type.layout.dimensions[0], kTensorType.layout.dimensions[0]);
  ASSERT_EQ(tensor_type.layout.has_strides, false);

  size_t size;
  ASSERT_EQ(LiteRtGetTensorBufferSize(tensor_buffer, &size), kLiteRtStatusOk);
  ASSERT_EQ(size, sizeof(kTensorData));

  size_t offset;
  ASSERT_EQ(LiteRtGetTensorBufferOffset(tensor_buffer, &offset),
            kLiteRtStatusOk);
  ASSERT_EQ(offset, 0);

  void* host_mem_addr;
  ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                   kLiteRtTensorBufferLockModeWrite),
            kLiteRtStatusOk);
  std::memcpy(host_mem_addr, kTensorData, sizeof(kTensorData));
  ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);

  ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                   kLiteRtTensorBufferLockModeRead),
            kLiteRtStatusOk);
  ASSERT_EQ(std::memcmp(host_mem_addr, kTensorData, sizeof(kTensorData)), 0);
  ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);

  LiteRtDestroyTensorBuffer(tensor_buffer);
  LiteRtDestroyEnvironment(env);
}

TEST(TensorBuffer, FastRpc) {
  if (!LiteRtHasFastRpcSupport()) {
    GTEST_SKIP()
        << "FastRPC buffers are not supported on this platform; skipping "
           "the test";
  }

  LiteRtEnvironment env;
  LITERT_ASSERT_OK(
      LiteRtCreateEnvironment(/*num_options=*/0, /*options=*/nullptr, &env));
  constexpr auto kTensorBufferType = kLiteRtTensorBufferTypeFastRpc;

  LiteRtTensorBuffer tensor_buffer;
  ASSERT_EQ(
      LiteRtCreateManagedTensorBuffer(env, kTensorBufferType, &kTensorType,
                                      sizeof(kTensorData), &tensor_buffer),
      kLiteRtStatusOk);

  LiteRtTensorBufferType buffer_type;
  ASSERT_EQ(LiteRtGetTensorBufferType(tensor_buffer, &buffer_type),
            kLiteRtStatusOk);
  ASSERT_EQ(buffer_type, kTensorBufferType);

  LiteRtRankedTensorType tensor_type;
  ASSERT_EQ(LiteRtGetTensorBufferTensorType(tensor_buffer, &tensor_type),
            kLiteRtStatusOk);
  ASSERT_EQ(tensor_type.element_type, kLiteRtElementTypeFloat32);
  ASSERT_EQ(tensor_type.layout.rank, 1);
  ASSERT_EQ(tensor_type.layout.dimensions[0], kTensorType.layout.dimensions[0]);
  ASSERT_EQ(tensor_type.layout.has_strides, false);

  size_t size;
  ASSERT_EQ(LiteRtGetTensorBufferSize(tensor_buffer, &size), kLiteRtStatusOk);
  ASSERT_EQ(size, sizeof(kTensorData));

  size_t offset;
  ASSERT_EQ(LiteRtGetTensorBufferOffset(tensor_buffer, &offset),
            kLiteRtStatusOk);
  ASSERT_EQ(offset, 0);

  void* host_mem_addr;
  ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                   kLiteRtTensorBufferLockModeWrite),
            kLiteRtStatusOk);
  std::memcpy(host_mem_addr, kTensorData, sizeof(kTensorData));
  ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);

  ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                   kLiteRtTensorBufferLockModeRead),
            kLiteRtStatusOk);
  ASSERT_EQ(std::memcmp(host_mem_addr, kTensorData, sizeof(kTensorData)), 0);
  ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);

  LiteRtDestroyTensorBuffer(tensor_buffer);
  LiteRtDestroyEnvironment(env);
}

TEST(TensorBuffer, Event) {
  LiteRtEnvironment env;
  LITERT_ASSERT_OK(
      LiteRtCreateEnvironment(/*num_options=*/0, /*options=*/nullptr, &env));
  constexpr auto kTensorBufferType = kLiteRtTensorBufferTypeHostMemory;

  LiteRtTensorBuffer tensor_buffer;
  ASSERT_EQ(
      LiteRtCreateManagedTensorBuffer(env, kTensorBufferType, &kTensorType,
                                      sizeof(kTensorData), &tensor_buffer),
      kLiteRtStatusOk);

  bool has_event = true;
  ASSERT_EQ(LiteRtHasTensorBufferEvent(tensor_buffer, &has_event),
            kLiteRtStatusOk);

  LiteRtEvent event = new LiteRtEventT;
  ASSERT_EQ(LiteRtSetTensorBufferEvent(tensor_buffer, event), kLiteRtStatusOk);

  has_event = false;
  ASSERT_EQ(LiteRtHasTensorBufferEvent(tensor_buffer, &has_event),
            kLiteRtStatusOk);
  EXPECT_TRUE(has_event);

  LiteRtEvent actual_event;
  ASSERT_EQ(LiteRtGetTensorBufferEvent(tensor_buffer, &actual_event),
            kLiteRtStatusOk);
  ASSERT_EQ(actual_event, event);

  ASSERT_EQ(LiteRtClearTensorBufferEvent(tensor_buffer), kLiteRtStatusOk);
  ASSERT_EQ(actual_event, event);

  has_event = true;
  ASSERT_EQ(LiteRtHasTensorBufferEvent(tensor_buffer, &has_event),
            kLiteRtStatusOk);
  EXPECT_FALSE(has_event);

  LiteRtDestroyTensorBuffer(tensor_buffer);
  LiteRtDestroyEnvironment(env);
}

#if LITERT_HAS_OPENGL_SUPPORT
TEST(TensorBuffer, GlBuffer) {
// MSAN does not support GPU tests.
#if defined(MEMORY_SANITIZER)
  GTEST_SKIP() << "GPU tests are not supported In msan";
#endif

  if (!LiteRtHasOpenGlSupport()) {
    GTEST_SKIP() << "OpenGL buffers are not supported on this platform; "
                    "skipping the test";
  }

  // Create an option with opengl display id zero. This trick initializes the
  // OpenGL environment at the LiteRtEnvironment creation time.
  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtAny null_display_id,
      litert::ToLiteRtAny(litert::LiteRtVariant(INT64_C(0))));
  const std::array<LiteRtEnvOption, 1> environment_options = {
      LiteRtEnvOption{
          /*.tag=*/kLiteRtEnvOptionTagEglDisplay,
          /*.value=*/null_display_id,
      },
  };
  LiteRtEnvironment env;
  LITERT_ASSERT_OK(LiteRtCreateEnvironment(environment_options.size(),
                                           environment_options.data(), &env));

  constexpr auto kTensorBufferType = kLiteRtTensorBufferTypeGlBuffer;

  LiteRtTensorBuffer tensor_buffer;
  ASSERT_EQ(
      LiteRtCreateManagedTensorBuffer(env, kTensorBufferType, &kTensorType,
                                      sizeof(kTensorData), &tensor_buffer),
      kLiteRtStatusOk);

  LiteRtTensorBufferType buffer_type;
  ASSERT_EQ(LiteRtGetTensorBufferType(tensor_buffer, &buffer_type),
            kLiteRtStatusOk);
  ASSERT_EQ(buffer_type, kTensorBufferType);

  LiteRtRankedTensorType tensor_type;
  ASSERT_EQ(LiteRtGetTensorBufferTensorType(tensor_buffer, &tensor_type),
            kLiteRtStatusOk);
  ASSERT_EQ(tensor_type.element_type, kLiteRtElementTypeFloat32);
  ASSERT_EQ(tensor_type.layout.rank, 1);
  ASSERT_EQ(tensor_type.layout.dimensions[0], kTensorType.layout.dimensions[0]);
  ASSERT_EQ(tensor_type.layout.has_strides, false);

  size_t size;
  ASSERT_EQ(LiteRtGetTensorBufferSize(tensor_buffer, &size), kLiteRtStatusOk);
  ASSERT_EQ(size, sizeof(kTensorData));

  size_t offset;
  ASSERT_EQ(LiteRtGetTensorBufferOffset(tensor_buffer, &offset),
            kLiteRtStatusOk);
  ASSERT_EQ(offset, 0);

  void* host_mem_addr;
  ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                   kLiteRtTensorBufferLockModeWrite),
            kLiteRtStatusOk);
  std::memcpy(host_mem_addr, kTensorData, sizeof(kTensorData));
  ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);

  ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                   kLiteRtTensorBufferLockModeRead),
            kLiteRtStatusOk);
  ASSERT_EQ(std::memcmp(host_mem_addr, kTensorData, sizeof(kTensorData)), 0);
  ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);

  LiteRtDestroyTensorBuffer(tensor_buffer);
  LiteRtDestroyEnvironment(env);
}
#endif  // LITERT_HAS_OPENGL_SUPPORT

#if LITERT_CUSTOM_TENSOR_BUFFER_TEST
#if LITERT_HAS_WEBGPU_SUPPORT
TEST(TensorBuffer, WebGpu) {
// MSAN does not support GPU tests.
#if defined(MEMORY_SANITIZER) || defined(THREAD_SANITIZER)
  GTEST_SKIP() << "GPU tests are not supported In msan or tsan";
#endif

  ml_drift::webgpu::Environment wgpu_env;
  LITERT_ASSERT_OK(wgpu_env.Initialize());

  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtAny device_id,
      litert::ToLiteRtAny(reinterpret_cast<int64_t>(wgpu_env.device().Get())));
  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtAny command_queue,
      litert::ToLiteRtAny(reinterpret_cast<int64_t>(wgpu_env.queue().Get())));
  const std::array<LiteRtEnvOption, 2> environment_options = {
      LiteRtEnvOption{.tag = kLiteRtEnvOptionTagWebGpuDevice,
                      .value = device_id},
      LiteRtEnvOption{.tag = kLiteRtEnvOptionTagWebGpuQueue,
                      .value = command_queue},
  };
  LiteRtEnvironment env;
  LITERT_ASSERT_OK(LiteRtCreateEnvironment(environment_options.size(),
                                           environment_options.data(), &env));

  constexpr auto kTensorBufferType = kLiteRtTensorBufferTypeWebGpuBuffer;
  LiteRtRegisterTensorBufferHandlers(
      env, kTensorBufferType, LiteRtCreateWebGpuMemory,
      LiteRtDestroyWebGpuMemory, LiteRtLockWebGpuMemory,
      LiteRtUnlockWebGpuMemory, LiteRtClearWebGpuMemory,
      LiteRtImportWebGpuMemory, kLiteRtEnvOptionTagWebGpuDevice,
      kLiteRtEnvOptionTagWebGpuQueue);

  LiteRtTensorBuffer tensor_buffer;
  ASSERT_EQ(
      LiteRtCreateManagedTensorBuffer(env, kTensorBufferType, &kTensorType,
                                      sizeof(kTensorData), &tensor_buffer),
      kLiteRtStatusOk);

  LiteRtTensorBufferType buffer_type;
  ASSERT_EQ(LiteRtGetTensorBufferType(tensor_buffer, &buffer_type),
            kLiteRtStatusOk);
  ASSERT_EQ(buffer_type, kTensorBufferType);

  LiteRtRankedTensorType tensor_type;
  ASSERT_EQ(LiteRtGetTensorBufferTensorType(tensor_buffer, &tensor_type),
            kLiteRtStatusOk);
  ASSERT_EQ(tensor_type.element_type, kLiteRtElementTypeFloat32);
  ASSERT_EQ(tensor_type.layout.rank, 1);
  ASSERT_EQ(tensor_type.layout.dimensions[0], kTensorType.layout.dimensions[0]);
  ASSERT_EQ(tensor_type.layout.has_strides, false);

  size_t size;
  ASSERT_EQ(LiteRtGetTensorBufferSize(tensor_buffer, &size), kLiteRtStatusOk);
  ASSERT_EQ(size, sizeof(kTensorData));

  size_t offset;
  ASSERT_EQ(LiteRtGetTensorBufferOffset(tensor_buffer, &offset),
            kLiteRtStatusOk);
  ASSERT_EQ(offset, 0);

  void* host_mem_addr;
  ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                   kLiteRtTensorBufferLockModeWrite),
            kLiteRtStatusOk);
  std::memcpy(host_mem_addr, kTensorData, sizeof(kTensorData));
  ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);

  ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                   kLiteRtTensorBufferLockModeRead),
            kLiteRtStatusOk);
  ASSERT_EQ(std::memcmp(host_mem_addr, kTensorData, sizeof(kTensorData)), 0);
  ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);

  ASSERT_EQ(LiteRtClearTensorBuffer(tensor_buffer), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                   kLiteRtTensorBufferLockModeRead),
            kLiteRtStatusOk);
  std::vector<uint8_t> zero_data(sizeof(kTensorData), 0);
  ASSERT_EQ(std::memcmp(host_mem_addr, zero_data.data(), zero_data.size()), 0);
  ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);

  LiteRtDestroyTensorBuffer(tensor_buffer);
  LiteRtDestroyEnvironment(env);
}

TEST(TensorBuffer, WebGpuCopyMemory) {
#if defined(MEMORY_SANITIZER) || defined(THREAD_SANITIZER)
  GTEST_SKIP() << "GPU tests are not supported In msan or tsan";
#endif

  ml_drift::webgpu::Environment wgpu_env;
  LITERT_ASSERT_OK(wgpu_env.Initialize());
  void* device = wgpu_env.device().Get();
  void* queue = wgpu_env.queue().Get();

  struct ScopedWebGpuMem {
    HwMemoryInfoPtr ptr = nullptr;
    ~ScopedWebGpuMem() {
      if (ptr != nullptr) {
        EXPECT_EQ(LiteRtDestroyWebGpuMemory(ptr), kLiteRtStatusOk);
      }
    }
  };

  auto verify_copy = [&](LiteRtTensorBufferType buf_type,
                         const LiteRtRankedTensorType& type,
                         const std::vector<float>& values) {
    const size_t bytes = values.size() * sizeof(float);
    ScopedWebGpuMem src;
    ScopedWebGpuMem dst;
    ASSERT_EQ(LiteRtCreateWebGpuMemory(device, queue, &type, buf_type, bytes,
                                       bytes, &src.ptr),
              kLiteRtStatusOk);
    ASSERT_EQ(LiteRtCreateWebGpuMemory(device, queue, &type, buf_type, bytes,
                                       bytes, &dst.ptr),
              kLiteRtStatusOk);

    void* mapped = nullptr;
    ASSERT_EQ(LiteRtLockWebGpuMemory(src.ptr, kLiteRtTensorBufferLockModeWrite,
                                     &mapped),
              kLiteRtStatusOk);
    std::memcpy(mapped, values.data(), bytes);
    ASSERT_EQ(LiteRtUnlockWebGpuMemory(src.ptr), kLiteRtStatusOk);

    ASSERT_EQ(LiteRtCopyWebGpuMemory(dst.ptr, src.ptr), kLiteRtStatusOk);

    mapped = nullptr;
    ASSERT_EQ(LiteRtLockWebGpuMemory(dst.ptr, kLiteRtTensorBufferLockModeRead,
                                     &mapped),
              kLiteRtStatusOk);
    EXPECT_EQ(std::memcmp(mapped, values.data(), bytes), 0);
    ASSERT_EQ(LiteRtUnlockWebGpuMemory(dst.ptr), kLiteRtStatusOk);
  };

  const std::vector<float> vals4 = {10.0f, 20.0f, 30.0f, 40.0f};
  verify_copy(kLiteRtTensorBufferTypeWebGpuBuffer, kTensorType, vals4);
  verify_copy(kLiteRtTensorBufferTypeWebGpuBufferFp16, kTensorType, vals4);
  verify_copy(kLiteRtTensorBufferTypeWebGpuBufferPacked, kTensorType, vals4);

  constexpr int32_t kTexDims[] = {1, 2, 2, 4};
  const LiteRtRankedTensorType tex_type = {kLiteRtElementTypeFloat32,
                                           litert::BuildLayout(kTexDims)};
  std::vector<float> vals16(16);
  for (int i = 0; i < 16; ++i) {
    vals16[i] = static_cast<float>(i + 1) * 0.5f;
  }
  verify_copy(kLiteRtTensorBufferTypeWebGpuTexture, tex_type, vals16);
  verify_copy(kLiteRtTensorBufferTypeWebGpuTextureFp16, tex_type, vals16);

  // Strided tensor rejected as Unsupported.
  LiteRtRankedTensorType strided_type = kTensorType;
  strided_type.layout.has_strides = true;
  strided_type.layout.strides[0] = 1;
  ScopedWebGpuMem strided_src;
  ScopedWebGpuMem strided_dst;
  ASSERT_EQ(LiteRtCreateWebGpuMemory(device, queue, &strided_type,
                                     kLiteRtTensorBufferTypeWebGpuBuffer,
                                     sizeof(kTensorData), sizeof(kTensorData),
                                     &strided_src.ptr),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtCreateWebGpuMemory(device, queue, &strided_type,
                                     kLiteRtTensorBufferTypeWebGpuBuffer,
                                     sizeof(kTensorData), sizeof(kTensorData),
                                     &strided_dst.ptr),
            kLiteRtStatusOk);
  EXPECT_EQ(LiteRtCopyWebGpuMemory(strided_dst.ptr, strided_src.ptr),
            kLiteRtStatusErrorUnsupported);

  // Missing CopySrc/CopyDst usage on imported buffers returns Unsupported.
  wgpu::BufferDescriptor no_copy_src_desc = {};
  no_copy_src_desc.size = 64;
  no_copy_src_desc.usage =
      wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
  wgpu::Buffer raw_no_copy_src =
      wgpu_env.device().CreateBuffer(&no_copy_src_desc);
  wgpu::BufferDescriptor no_copy_dst_desc = {};
  no_copy_dst_desc.size = 64;
  no_copy_dst_desc.usage =
      wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc;
  wgpu::Buffer raw_no_copy_dst =
      wgpu_env.device().CreateBuffer(&no_copy_dst_desc);
  ScopedWebGpuMem imp_src;
  ScopedWebGpuMem imp_dst;
  ASSERT_EQ(LiteRtImportWebGpuMemory(device, queue, &kTensorType,
                                     kLiteRtTensorBufferTypeWebGpuBufferPacked,
                                     raw_no_copy_src.Get(), 64,
                                     sizeof(kTensorData), &imp_src.ptr),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtImportWebGpuMemory(device, queue, &kTensorType,
                                     kLiteRtTensorBufferTypeWebGpuBufferPacked,
                                     raw_no_copy_dst.Get(), 64,
                                     sizeof(kTensorData), &imp_dst.ptr),
            kLiteRtStatusOk);
  EXPECT_EQ(LiteRtCopyWebGpuMemory(imp_dst.ptr, imp_src.ptr),
            kLiteRtStatusErrorUnsupported);

  // Cross-device copy returns Unsupported.
  ml_drift::webgpu::Environment other_wgpu_env;
  LITERT_ASSERT_OK(other_wgpu_env.Initialize());
  ScopedWebGpuMem dev1_buf;
  ScopedWebGpuMem dev2_buf;
  ASSERT_EQ(LiteRtCreateWebGpuMemory(device, queue, &kTensorType,
                                     kLiteRtTensorBufferTypeWebGpuBuffer,
                                     sizeof(kTensorData), sizeof(kTensorData),
                                     &dev1_buf.ptr),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtCreateWebGpuMemory(
                other_wgpu_env.device().Get(), other_wgpu_env.queue().Get(),
                &kTensorType, kLiteRtTensorBufferTypeWebGpuBuffer,
                sizeof(kTensorData), sizeof(kTensorData), &dev2_buf.ptr),
            kLiteRtStatusOk);
  EXPECT_EQ(LiteRtCopyWebGpuMemory(dev2_buf.ptr, dev1_buf.ptr),
            kLiteRtStatusErrorUnsupported);
}
#endif  // LITERT_HAS_WEBGPU_SUPPORT

#if LITERT_HAS_VULKAN_SUPPORT
namespace {

struct VulkanTestEnv {
  std::unique_ptr<litert::ml_drift::SharedVulkanEnv> vk_env;
  LiteRtEnvironment env = nullptr;

  ~VulkanTestEnv() {
    if (env != nullptr) {
      LiteRtDestroyEnvironment(env);
    }
  }
};

void InitVulkanTestEnv(VulkanTestEnv* test_env) {
  test_env->vk_env = litert::ml_drift::SharedVulkanEnv::Create();
  ASSERT_NE(test_env->vk_env, nullptr);

  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtAny vulkan_env,
      litert::ToLiteRtAny(reinterpret_cast<int64_t>(test_env->vk_env.get())));
  const std::array<LiteRtEnvOption, 1> environment_options = {
      LiteRtEnvOption{.tag = kLiteRtEnvOptionTagVulkanEnvironment,
                      .value = vulkan_env},
  };
  LITERT_ASSERT_OK(LiteRtCreateEnvironment(
      environment_options.size(), environment_options.data(), &test_env->env));
}

}  // namespace

TEST(TensorBuffer, Vulkan) {
// MSAN does not support GPU tests.
#if defined(MEMORY_SANITIZER) || defined(THREAD_SANITIZER)
  GTEST_SKIP() << "GPU tests are not supported In msan or tsan";
#endif

  VulkanTestEnv test_env;
  ASSERT_NO_FATAL_FAILURE(InitVulkanTestEnv(&test_env));
  LiteRtEnvironment env = test_env.env;
  auto& vk_env = *test_env.vk_env;

  constexpr auto kTensorBufferType = kLiteRtTensorBufferTypeVulkanBuffer;
  LiteRtRegisterTensorBufferHandlers(
      env, kTensorBufferType, LiteRtCreateVulkanMemory,
      LiteRtDestroyVulkanMemory, LiteRtLockVulkanMemory,
      LiteRtUnlockVulkanMemory, LiteRtClearVulkanMemory,
      /*import_handler=*/nullptr, kLiteRtEnvOptionTagVulkanEnvironment,
      (LiteRtEnvOptionTag)0);

  LiteRtTensorBuffer tensor_buffer;
  ASSERT_EQ(
      LiteRtCreateManagedTensorBuffer(env, kTensorBufferType, &kTensorType,
                                      sizeof(kTensorData), &tensor_buffer),
      kLiteRtStatusOk);

  LiteRtTensorBufferType buffer_type;
  ASSERT_EQ(LiteRtGetTensorBufferType(tensor_buffer, &buffer_type),
            kLiteRtStatusOk);
  ASSERT_EQ(buffer_type, kTensorBufferType);

  LiteRtRankedTensorType tensor_type;
  ASSERT_EQ(LiteRtGetTensorBufferTensorType(tensor_buffer, &tensor_type),
            kLiteRtStatusOk);
  ASSERT_EQ(tensor_type.element_type, kLiteRtElementTypeFloat32);
  ASSERT_EQ(tensor_type.layout.rank, 1);
  ASSERT_EQ(tensor_type.layout.dimensions[0], kTensorType.layout.dimensions[0]);
  ASSERT_EQ(tensor_type.layout.has_strides, false);

  size_t size;
  ASSERT_EQ(LiteRtGetTensorBufferSize(tensor_buffer, &size), kLiteRtStatusOk);
  ASSERT_EQ(size, sizeof(kTensorData));

  size_t offset;
  ASSERT_EQ(LiteRtGetTensorBufferOffset(tensor_buffer, &offset),
            kLiteRtStatusOk);
  ASSERT_EQ(offset, 0);

  void* host_mem_addr;
  ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                   kLiteRtTensorBufferLockModeWrite),
            kLiteRtStatusOk);
  std::memcpy(host_mem_addr, kTensorData, sizeof(kTensorData));
  ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);
  LITERT_ASSERT_OK(vk_env.SubmitCommandBuffer(/*wait_for_completion=*/true));

  ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                   kLiteRtTensorBufferLockModeRead),
            kLiteRtStatusOk);
  ASSERT_EQ(std::memcmp(host_mem_addr, kTensorData, sizeof(kTensorData)), 0);
  ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);
  LITERT_ASSERT_OK(vk_env.SubmitCommandBuffer(/*wait_for_completion=*/true));

  ASSERT_EQ(LiteRtClearTensorBuffer(tensor_buffer), kLiteRtStatusOk);
  LITERT_ASSERT_OK(vk_env.SubmitCommandBuffer(/*wait_for_completion=*/true));

  ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                   kLiteRtTensorBufferLockModeRead),
            kLiteRtStatusOk);
  std::vector<uint8_t> zero_data(sizeof(kTensorData), 0);
  ASSERT_EQ(std::memcmp(host_mem_addr, zero_data.data(), zero_data.size()), 0);
  ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);
  LITERT_ASSERT_OK(vk_env.SubmitCommandBuffer(/*wait_for_completion=*/true));

  LiteRtDestroyTensorBuffer(tensor_buffer);
}

TEST(TensorBuffer, VulkanWriteThenReadWithoutIntermediateSubmit) {
// MSAN does not support GPU tests.
#if defined(MEMORY_SANITIZER) || defined(THREAD_SANITIZER)
  GTEST_SKIP() << "GPU tests are not supported In msan or tsan";
#endif

  VulkanTestEnv test_env;
  ASSERT_NO_FATAL_FAILURE(InitVulkanTestEnv(&test_env));
  LiteRtEnvironment env = test_env.env;
  auto& vk_env = *test_env.vk_env;

  constexpr float kUpdatedTensorData[] = {50, 60, 70, 80};
  static_assert(sizeof(kUpdatedTensorData) == sizeof(kTensorData));

  for (LiteRtTensorBufferType buffer_type :
       {kLiteRtTensorBufferTypeVulkanBufferPacked,
        kLiteRtTensorBufferTypeVulkanBuffer,
        kLiteRtTensorBufferTypeVulkanTexture}) {
    SCOPED_TRACE(buffer_type);
    LiteRtRegisterTensorBufferHandlers(
        env, buffer_type, LiteRtCreateVulkanMemory, LiteRtDestroyVulkanMemory,
        LiteRtLockVulkanMemory, LiteRtUnlockVulkanMemory,
        LiteRtClearVulkanMemory, /*import_handler=*/nullptr,
        kLiteRtEnvOptionTagVulkanEnvironment, (LiteRtEnvOptionTag)0);

    LiteRtTensorBuffer tensor_buffer;
    ASSERT_EQ(
        LiteRtCreateManagedTensorBuffer(env, buffer_type, &kTensorType,
                                        sizeof(kTensorData), &tensor_buffer),
        kLiteRtStatusOk);

    void* host_mem_addr;
    ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                     kLiteRtTensorBufferLockModeWrite),
              kLiteRtStatusOk);
    std::memcpy(host_mem_addr, kTensorData, sizeof(kTensorData));
    ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);

    // Reading immediately without a manual SubmitCommandBuffer() reuses the
    // staging buffer referenced by the pending upload and synchronizes the
    // upload before download. Use-after-destroy of the staging buffer is only
    // reliably caught with Vulkan validation layers.
    ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                     kLiteRtTensorBufferLockModeRead),
              kLiteRtStatusOk);
    EXPECT_EQ(std::memcmp(host_mem_addr, kTensorData, sizeof(kTensorData)), 0);
    ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);

    // Consecutive readback must handle the TRANSFER_SRC_OPTIMAL image layout.
    ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                     kLiteRtTensorBufferLockModeRead),
              kLiteRtStatusOk);
    EXPECT_EQ(std::memcmp(host_mem_addr, kTensorData, sizeof(kTensorData)), 0);
    ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);

    // Write immediately followed by Clear (without an intermediate Read)
    // exercises WAW synchronization against an unsubmitted upload. A missing
    // barrier is only reliably caught with Vulkan synchronization validation.
    ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                     kLiteRtTensorBufferLockModeWrite),
              kLiteRtStatusOk);
    std::memcpy(host_mem_addr, kTensorData, sizeof(kTensorData));
    ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);

    ASSERT_EQ(LiteRtClearTensorBuffer(tensor_buffer), kLiteRtStatusOk);
    ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                     kLiteRtTensorBufferLockModeRead),
              kLiteRtStatusOk);
    std::vector<uint8_t> zero_data(sizeof(kTensorData), 0);
    EXPECT_EQ(std::memcmp(host_mem_addr, zero_data.data(), zero_data.size()),
              0);
    ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);

    // Clear followed immediately by Write avoids a blocking wait because
    // neither buffer clears nor image clears touch the staging buffer.
    ASSERT_EQ(LiteRtClearTensorBuffer(tensor_buffer), kLiteRtStatusOk);
    const uint64_t epoch_after_clear = vk_env.completed_wait_epoch();
    ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                     kLiteRtTensorBufferLockModeWrite),
              kLiteRtStatusOk);
    std::memcpy(host_mem_addr, kUpdatedTensorData, sizeof(kUpdatedTensorData));
    ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);
    EXPECT_EQ(vk_env.completed_wait_epoch(), epoch_after_clear);
    ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                     kLiteRtTensorBufferLockModeRead),
              kLiteRtStatusOk);
    EXPECT_EQ(std::memcmp(host_mem_addr, kUpdatedTensorData,
                          sizeof(kUpdatedTensorData)),
              0);
    ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);

    // Consecutive writes without an intermediate submit must wait before
    // overwriting the persistent staging buffer.
    ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                     kLiteRtTensorBufferLockModeWrite),
              kLiteRtStatusOk);
    std::memcpy(host_mem_addr, kTensorData, sizeof(kTensorData));
    ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);

    const uint64_t epoch_before_overwrite = vk_env.completed_wait_epoch();
    ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                     kLiteRtTensorBufferLockModeWrite),
              kLiteRtStatusOk);
    std::memcpy(host_mem_addr, kUpdatedTensorData, sizeof(kUpdatedTensorData));
    ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);
    EXPECT_GT(vk_env.completed_wait_epoch(), epoch_before_overwrite);

    ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                     kLiteRtTensorBufferLockModeRead),
              kLiteRtStatusOk);
    EXPECT_EQ(std::memcmp(host_mem_addr, kUpdatedTensorData,
                          sizeof(kUpdatedTensorData)),
              0);
    ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);

    // Writing again after an async submission must wait for the in-flight copy
    // before reusing the staging buffer.
    ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                     kLiteRtTensorBufferLockModeWrite),
              kLiteRtStatusOk);
    std::memcpy(host_mem_addr, kTensorData, sizeof(kTensorData));
    ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);

    const uint64_t epoch_before_async_overwrite = vk_env.completed_wait_epoch();
    LITERT_ASSERT_OK(vk_env.SubmitCommandBuffer(/*wait_for_completion=*/false));
    EXPECT_EQ(vk_env.completed_wait_epoch(), epoch_before_async_overwrite);

    ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                     kLiteRtTensorBufferLockModeWrite),
              kLiteRtStatusOk);
    std::memcpy(host_mem_addr, kUpdatedTensorData, sizeof(kUpdatedTensorData));
    ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);
    EXPECT_GT(vk_env.completed_wait_epoch(), epoch_before_async_overwrite);

    ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                     kLiteRtTensorBufferLockModeRead),
              kLiteRtStatusOk);
    EXPECT_EQ(std::memcmp(host_mem_addr, kUpdatedTensorData,
                          sizeof(kUpdatedTensorData)),
              0);
    ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);

    // Destroying a tensor buffer with a pending upload must wait before freeing
    // the staging buffer and GPU tensor.
    ASSERT_EQ(LiteRtLockTensorBuffer(tensor_buffer, &host_mem_addr,
                                     kLiteRtTensorBufferLockModeWrite),
              kLiteRtStatusOk);
    std::memcpy(host_mem_addr, kTensorData, sizeof(kTensorData));
    ASSERT_EQ(LiteRtUnlockTensorBuffer(tensor_buffer), kLiteRtStatusOk);

    const uint64_t epoch_before_destroy = vk_env.completed_wait_epoch();
    LiteRtDestroyTensorBuffer(tensor_buffer);
    EXPECT_GT(vk_env.completed_wait_epoch(), epoch_before_destroy);

    // Destroying a tensor buffer with a pending clear must wait before freeing
    // the GPU tensor.
    LiteRtTensorBuffer clear_tensor_buffer;
    ASSERT_EQ(LiteRtCreateManagedTensorBuffer(env, buffer_type, &kTensorType,
                                              sizeof(kTensorData),
                                              &clear_tensor_buffer),
              kLiteRtStatusOk);
    ASSERT_EQ(LiteRtClearTensorBuffer(clear_tensor_buffer), kLiteRtStatusOk);
    const uint64_t epoch_before_clear_destroy = vk_env.completed_wait_epoch();
    LiteRtDestroyTensorBuffer(clear_tensor_buffer);
    EXPECT_GT(vk_env.completed_wait_epoch(), epoch_before_clear_destroy);
  }
}

TEST(TensorBuffer, VulkanCopyMemory) {
#if defined(MEMORY_SANITIZER) || defined(THREAD_SANITIZER)
  GTEST_SKIP() << "GPU tests are not supported In msan or tsan";
#endif

  std::unique_ptr<litert::ml_drift::SharedVulkanEnv> vk_env =
      litert::ml_drift::SharedVulkanEnv::Create();
  ASSERT_NE(vk_env, nullptr);

  struct ScopedVulkanMem {
    HwMemoryInfoPtr ptr = nullptr;
    ~ScopedVulkanMem() {
      if (ptr != nullptr) {
        EXPECT_EQ(LiteRtDestroyVulkanMemory(ptr), kLiteRtStatusOk);
      }
    }
  };

  auto verify_copy = [&](LiteRtTensorBufferType buf_type,
                         const LiteRtRankedTensorType& type,
                         const std::vector<float>& values,
                         bool submit_upload_before_copy) {
    const size_t bytes = values.size() * sizeof(float);
    ScopedVulkanMem src;
    ScopedVulkanMem dst;
    ASSERT_EQ(LiteRtCreateVulkanMemory(vk_env.get(), /*queue_id=*/nullptr,
                                       &type, buf_type, bytes, bytes, &src.ptr),
              kLiteRtStatusOk);
    ASSERT_EQ(LiteRtCreateVulkanMemory(vk_env.get(), /*queue_id=*/nullptr,
                                       &type, buf_type, bytes, bytes, &dst.ptr),
              kLiteRtStatusOk);

    void* mapped = nullptr;
    ASSERT_EQ(LiteRtLockVulkanMemory(src.ptr, kLiteRtTensorBufferLockModeWrite,
                                     &mapped),
              kLiteRtStatusOk);
    std::memcpy(mapped, values.data(), bytes);
    ASSERT_EQ(LiteRtUnlockVulkanMemory(src.ptr), kLiteRtStatusOk);
    if (submit_upload_before_copy) {
      LITERT_ASSERT_OK(
          vk_env->SubmitCommandBuffer(/*wait_for_completion=*/true));
    }

    ASSERT_EQ(LiteRtCopyVulkanMemory(dst.ptr, src.ptr), kLiteRtStatusOk);

    mapped = nullptr;
    ASSERT_EQ(LiteRtLockVulkanMemory(dst.ptr, kLiteRtTensorBufferLockModeRead,
                                     &mapped),
              kLiteRtStatusOk);
    EXPECT_EQ(std::memcmp(mapped, values.data(), bytes), 0);
    ASSERT_EQ(LiteRtUnlockVulkanMemory(dst.ptr), kLiteRtStatusOk);
  };

  const std::vector<float> vals4 = {10.0f, 20.0f, 30.0f, 40.0f};
  verify_copy(kLiteRtTensorBufferTypeVulkanBuffer, kTensorType, vals4,
              /*submit_upload_before_copy=*/true);
  verify_copy(kLiteRtTensorBufferTypeVulkanBufferFp16, kTensorType, vals4,
              /*submit_upload_before_copy=*/true);
  verify_copy(kLiteRtTensorBufferTypeVulkanBufferPacked, kTensorType, vals4,
              /*submit_upload_before_copy=*/false);

  constexpr int32_t kTexDims[] = {1, 2, 2, 4};
  const LiteRtRankedTensorType tex_type = {kLiteRtElementTypeFloat32,
                                           litert::BuildLayout(kTexDims)};
  std::vector<float> vals16(16);
  for (int i = 0; i < 16; ++i) {
    vals16[i] = static_cast<float>(i + 1) * 0.5f;
  }
  // Copy texture immediately after an unsubmitted LiteRtUnlockVulkanMemory
  // upload on src.
  verify_copy(kLiteRtTensorBufferTypeVulkanTexture, tex_type, vals16,
              /*submit_upload_before_copy=*/false);
  verify_copy(kLiteRtTensorBufferTypeVulkanTextureFp16, tex_type, vals16,
              /*submit_upload_before_copy=*/false);
  verify_copy(kLiteRtTensorBufferTypeVulkanImageBuffer, tex_type, vals16,
              /*submit_upload_before_copy=*/false);
  verify_copy(kLiteRtTensorBufferTypeVulkanImageBufferFp16, tex_type, vals16,
              /*submit_upload_before_copy=*/false);

  // Strided tensors must be rejected as Unsupported.
  LiteRtRankedTensorType strided_type = kTensorType;
  strided_type.layout.has_strides = true;
  strided_type.layout.strides[0] = 1;
  ScopedVulkanMem strided_src;
  ScopedVulkanMem strided_dst;
  ASSERT_EQ(LiteRtCreateVulkanMemory(
                vk_env.get(), /*queue_id=*/nullptr, &strided_type,
                kLiteRtTensorBufferTypeVulkanBuffer, sizeof(kTensorData),
                sizeof(kTensorData), &strided_src.ptr),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtCreateVulkanMemory(
                vk_env.get(), /*queue_id=*/nullptr, &strided_type,
                kLiteRtTensorBufferTypeVulkanBuffer, sizeof(kTensorData),
                sizeof(kTensorData), &strided_dst.ptr),
            kLiteRtStatusOk);
  EXPECT_EQ(LiteRtCopyVulkanMemory(strided_dst.ptr, strided_src.ptr),
            kLiteRtStatusErrorUnsupported);

  // Buffer-type mismatch returns Unsupported.
  ScopedVulkanMem buf_mem;
  ScopedVulkanMem packed_mem;
  ASSERT_EQ(LiteRtCreateVulkanMemory(
                vk_env.get(), /*queue_id=*/nullptr, &kTensorType,
                kLiteRtTensorBufferTypeVulkanBuffer, sizeof(kTensorData),
                sizeof(kTensorData), &buf_mem.ptr),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtCreateVulkanMemory(
                vk_env.get(), /*queue_id=*/nullptr, &kTensorType,
                kLiteRtTensorBufferTypeVulkanBufferPacked, sizeof(kTensorData),
                sizeof(kTensorData), &packed_mem.ptr),
            kLiteRtStatusOk);
  EXPECT_EQ(LiteRtCopyVulkanMemory(packed_mem.ptr, buf_mem.ptr),
            kLiteRtStatusErrorUnsupported);

  // Element-type mismatch on equal-byte packed buffers returns InvalidArgument.
  LiteRtRankedTensorType int32_type = kTensorType;
  int32_type.element_type = kLiteRtElementTypeInt32;
  ScopedVulkanMem i32_packed;
  ASSERT_EQ(LiteRtCreateVulkanMemory(
                vk_env.get(), /*queue_id=*/nullptr, &int32_type,
                kLiteRtTensorBufferTypeVulkanBufferPacked, sizeof(kTensorData),
                sizeof(kTensorData), &i32_packed.ptr),
            kLiteRtStatusOk);
  EXPECT_EQ(LiteRtCopyVulkanMemory(i32_packed.ptr, packed_mem.ptr),
            kLiteRtStatusErrorInvalidArgument);

  // Cross-SharedVulkanEnv copy returns Unsupported.
  std::unique_ptr<litert::ml_drift::SharedVulkanEnv> other_vk_env =
      litert::ml_drift::SharedVulkanEnv::Create();
  ASSERT_NE(other_vk_env, nullptr);
  {
    ScopedVulkanMem other_buf;
    ASSERT_EQ(LiteRtCreateVulkanMemory(
                  other_vk_env.get(), /*queue_id=*/nullptr, &kTensorType,
                  kLiteRtTensorBufferTypeVulkanBuffer, sizeof(kTensorData),
                  sizeof(kTensorData), &other_buf.ptr),
              kLiteRtStatusOk);
    EXPECT_EQ(LiteRtCopyVulkanMemory(other_buf.ptr, buf_mem.ptr),
              kLiteRtStatusErrorUnsupported);
  }
}
#endif  // LITERT_HAS_VULKAN_SUPPORT
#endif  // LITERT_CUSTOM_TENSOR_BUFFER_TEST
