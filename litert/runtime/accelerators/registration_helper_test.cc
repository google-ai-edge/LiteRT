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

#include "litert/runtime/accelerators/registration_helper.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <gtest/gtest.h>
#include "litert/c/internal/litert_accelerator_def.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_any.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_expected.h"
#include "litert/core/environment.h"
#include "litert/runtime/custom_buffer.h"

namespace litert::internal {
namespace {

struct FakeHwMemoryInfo : public HwMemoryInfo {
  LiteRtGpuDeviceId device_id;
  LiteRtGpuQueueId queue_id;
  LiteRtTensorBufferType buffer_type;
};

LiteRtStatus FakeGetName(LiteRtAcceleratorConst, const char** name) {
  *name = "FakeHybridGpu";
  return kLiteRtStatusOk;
}

LiteRtStatus FakeGetVersion(LiteRtAcceleratorConst, LiteRtApiVersion* version) {
  *version = {1, 0, 0};
  return kLiteRtStatusOk;
}

LiteRtStatus FakeGetHardwareSupport(LiteRtAcceleratorConst,
                                    LiteRtHwAcceleratorSet* support) {
  *support = kLiteRtHwAcceleratorGpu;
  return kLiteRtStatusOk;
}

LiteRtStatus FakeIsJit(LiteRtAcceleratorConst, bool* is_jit) {
  *is_jit = true;
  return kLiteRtStatusOk;
}

LiteRtStatus FakeCreateDelegate(LiteRtRuntimeContext*, LiteRtEnvironment,
                                LiteRtAcceleratorConst, LiteRtOptions,
                                LiteRtDelegateWrapper*) {
  return kLiteRtStatusOk;
}

LiteRtStatus FakeCreateBuffer(LiteRtGpuDeviceId device_id,
                              LiteRtGpuQueueId queue_id,
                              const LiteRtRankedTensorType*,
                              LiteRtTensorBufferType buffer_type, size_t,
                              size_t, HwMemoryInfoPtr* hw_memory_info) {
  auto info = std::make_unique<FakeHwMemoryInfo>();
  info->device_id = device_id;
  info->queue_id = queue_id;
  info->buffer_type = buffer_type;
  info->memory_handle = info.get();
  info->raw_handle = info.get();
  *hw_memory_info = info.release();
  return kLiteRtStatusOk;
}

LiteRtStatus FakeDestroyBuffer(HwMemoryInfoPtr hw_memory_info) {
  delete static_cast<FakeHwMemoryInfo*>(hw_memory_info);
  return kLiteRtStatusOk;
}

LiteRtStatus FakeLockBuffer(HwMemoryInfoPtr, LiteRtTensorBufferLockMode,
                            void**) {
  return kLiteRtStatusOk;
}

LiteRtStatus FakeUnlockBuffer(HwMemoryInfoPtr) { return kLiteRtStatusOk; }

LiteRtAcceleratorDef MakeHybridAcceleratorDef() {
  return LiteRtAcceleratorDef{
      .abi_header =
          {
              .struct_size = sizeof(LiteRtAcceleratorDefV1),
              .major_version = 1,
              .minor_version = 0,
              .reserved = 0,
          },
      .get_name = FakeGetName,
      .get_version = FakeGetVersion,
      .get_hardware_support = FakeGetHardwareSupport,
      .is_tflite_delegate_responsible_for_jit_compilation = FakeIsJit,
      .create_delegate = FakeCreateDelegate,
      .start_metrics_collection = nullptr,
      .stop_metrics_collection = nullptr,
      .buffer_handlers =
          {
              .create_func = FakeCreateBuffer,
              .destroy_func = FakeDestroyBuffer,
              .lock_func = FakeLockBuffer,
              .unlock_func = FakeUnlockBuffer,
              .clear_func = nullptr,
              .import_func = nullptr,
              .device_tag = kLiteRtEnvOptionTagWebGpuDevice,
              .queue_tag = kLiteRtEnvOptionTagWebGpuQueue,
              .num_supported_buffer_types = 3,
              .supported_buffer_types =
                  {
                      kLiteRtTensorBufferTypeWebGpuBuffer,
                      kLiteRtTensorBufferTypeOpenClBuffer,
                      kLiteRtTensorBufferTypeMetalBuffer,
                  },
          },
  };
}

TEST(RegistrationHelperTest, MapsOpenClAndWebGpuBufferTagsPerBackend) {
  constexpr std::uintptr_t kWebGpuDevice = 0x3001;
  constexpr std::uintptr_t kWebGpuQueue = 0x4001;
  constexpr std::uintptr_t kClContext = 0x5001;
  constexpr std::uintptr_t kClQueue = 0x6001;

  std::vector<LiteRtEnvOption> options = {
      {kLiteRtEnvOptionTagWebGpuDevice,
       LiteRtAny{kLiteRtAnyTypeInt,
                 {.int_value = static_cast<int64_t>(kWebGpuDevice)}}},
      {kLiteRtEnvOptionTagWebGpuQueue,
       LiteRtAny{kLiteRtAnyTypeInt,
                 {.int_value = static_cast<int64_t>(kWebGpuQueue)}}},
      {kLiteRtEnvOptionTagOpenClContext,
       LiteRtAny{kLiteRtAnyTypeInt,
                 {.int_value = static_cast<int64_t>(kClContext)}}},
      {kLiteRtEnvOptionTagOpenClCommandQueue,
       LiteRtAny{kLiteRtAnyTypeInt,
                 {.int_value = static_cast<int64_t>(kClQueue)}}},
  };
  Expected<LiteRtEnvironmentT::Ptr> env =
      LiteRtEnvironmentT::CreateWithOptions(options);
  ASSERT_TRUE(env.HasValue());

  LiteRtAcceleratorDef def = MakeHybridAcceleratorDef();
  ASSERT_EQ(RegisterAcceleratorFromDef(env->get(), &def), kLiteRtStatusOk);

  LiteRtRankedTensorType tensor_type{};
  Expected<CustomBuffer> webgpu_buf = CustomBuffer::Alloc(
      env->get(), tensor_type, kLiteRtTensorBufferTypeWebGpuBuffer, 16, 16);
  ASSERT_TRUE(webgpu_buf.HasValue());
  auto* webgpu_info =
      static_cast<FakeHwMemoryInfo*>(webgpu_buf->hw_memory_info());
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(webgpu_info->device_id),
            kWebGpuDevice);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(webgpu_info->queue_id),
            kWebGpuQueue);

  Expected<CustomBuffer> opencl_buf = CustomBuffer::Alloc(
      env->get(), tensor_type, kLiteRtTensorBufferTypeOpenClBuffer, 16, 16);
  ASSERT_TRUE(opencl_buf.HasValue());
  auto* opencl_info =
      static_cast<FakeHwMemoryInfo*>(opencl_buf->hw_memory_info());
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(opencl_info->device_id),
            kClContext);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(opencl_info->queue_id), kClQueue);

  // Other buffer types preserve the tags declared on the accelerator def.
  Expected<CustomBuffer> metal_buf = CustomBuffer::Alloc(
      env->get(), tensor_type, kLiteRtTensorBufferTypeMetalBuffer, 16, 16);
  ASSERT_TRUE(metal_buf.HasValue());
  auto* metal_info =
      static_cast<FakeHwMemoryInfo*>(metal_buf->hw_memory_info());
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(metal_info->device_id),
            kWebGpuDevice);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(metal_info->queue_id),
            kWebGpuQueue);
}

TEST(RegistrationHelperTest, MultipleEnvironmentsResolveOwnOpenClResources) {
  constexpr std::uintptr_t kClContext1 = 0x1001;
  constexpr std::uintptr_t kClQueue1 = 0x2001;
  constexpr std::uintptr_t kClContext2 = 0x1002;
  constexpr std::uintptr_t kClQueue2 = 0x2002;

  std::vector<LiteRtEnvOption> options1 = {
      {kLiteRtEnvOptionTagOpenClContext,
       LiteRtAny{kLiteRtAnyTypeInt,
                 {.int_value = static_cast<int64_t>(kClContext1)}}},
      {kLiteRtEnvOptionTagOpenClCommandQueue,
       LiteRtAny{kLiteRtAnyTypeInt,
                 {.int_value = static_cast<int64_t>(kClQueue1)}}},
  };
  std::vector<LiteRtEnvOption> options2 = {
      {kLiteRtEnvOptionTagOpenClContext,
       LiteRtAny{kLiteRtAnyTypeInt,
                 {.int_value = static_cast<int64_t>(kClContext2)}}},
      {kLiteRtEnvOptionTagOpenClCommandQueue,
       LiteRtAny{kLiteRtAnyTypeInt,
                 {.int_value = static_cast<int64_t>(kClQueue2)}}},
  };

  Expected<LiteRtEnvironmentT::Ptr> env1 =
      LiteRtEnvironmentT::CreateWithOptions(options1);
  ASSERT_TRUE(env1.HasValue());

  Expected<LiteRtEnvironmentT::Ptr> env2 =
      LiteRtEnvironmentT::CreateWithOptions(options2);
  ASSERT_TRUE(env2.HasValue());

  LiteRtAcceleratorDef def = MakeHybridAcceleratorDef();
  ASSERT_EQ(RegisterAcceleratorFromDef(env1->get(), &def), kLiteRtStatusOk);
  ASSERT_EQ(RegisterAcceleratorFromDef(env2->get(), &def), kLiteRtStatusOk);

  LiteRtRankedTensorType tensor_type{};
  Expected<CustomBuffer> buf1 = CustomBuffer::Alloc(
      env1->get(), tensor_type, kLiteRtTensorBufferTypeOpenClBuffer, 16, 16);
  ASSERT_TRUE(buf1.HasValue());
  auto* info1 = static_cast<FakeHwMemoryInfo*>(buf1->hw_memory_info());
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(info1->device_id), kClContext1);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(info1->queue_id), kClQueue1);

  Expected<CustomBuffer> buf2 = CustomBuffer::Alloc(
      env2->get(), tensor_type, kLiteRtTensorBufferTypeOpenClBuffer, 16, 16);
  ASSERT_TRUE(buf2.HasValue());
  auto* info2 = static_cast<FakeHwMemoryInfo*>(buf2->hw_memory_info());
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(info2->device_id), kClContext2);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(info2->queue_id), kClQueue2);
}

TEST(RegistrationHelperTest, LegacyV1_0StructSizeIgnoresOutOfBoundsCopyFunc) {
  static int copy_call_count = 0;
  copy_call_count = 0;
  auto sentinel_copy = [](HwMemoryInfoPtr, HwMemoryInfoPtr) -> LiteRtStatus {
    ++copy_call_count;
    return kLiteRtStatusOk;
  };

  Expected<LiteRtEnvironmentT::Ptr> env =
      LiteRtEnvironmentT::CreateWithOptions({});
  ASSERT_TRUE(env.HasValue());

  LiteRtAcceleratorDef def = MakeHybridAcceleratorDef();
  def.abi_header.struct_size =
      offsetof(LiteRtAcceleratorDefV1, buffer_handlers.copy_func);
  def.abi_header.minor_version = 0;
  def.buffer_handlers.copy_func = sentinel_copy;

  ASSERT_EQ(RegisterAcceleratorFromDef(env->get(), &def), kLiteRtStatusOk);

  LiteRtRankedTensorType tensor_type{};
  Expected<CustomBuffer> src = CustomBuffer::Alloc(
      env->get(), tensor_type, kLiteRtTensorBufferTypeOpenClBuffer, 16, 16);
  ASSERT_TRUE(src.HasValue());
  Expected<CustomBuffer> dst = CustomBuffer::Alloc(
      env->get(), tensor_type, kLiteRtTensorBufferTypeOpenClBuffer, 16, 16);
  ASSERT_TRUE(dst.HasValue());

  Expected<void> copy_result = dst->CopyFrom(*src);
  ASSERT_FALSE(copy_result.HasValue());
  EXPECT_EQ(copy_result.Error().Status(), kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(copy_call_count, 0);
}

}  // namespace
}  // namespace litert::internal
