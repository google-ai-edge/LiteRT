// Copyright 2025 Google LLC.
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

#include "litert/runtime/tensor_buffer_registry.h"

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <memory>

#include <gtest/gtest.h>
#include "litert/c/internal/litert_custom_tensor_buffer_handlers_def.h"
#include "litert/c/internal/litert_logging.h"
#include "litert/c/internal/litert_tensor_buffer_registry.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_layout.h"
#include "litert/cc/litert_macros.h"
#include "litert/runtime/tensor_buffer.h"
#include "litert/test/matchers.h"

namespace {

struct CustomHwMemoryInfo : public HwMemoryInfoV1 {
  size_t bytes;
  void* mapped_ptr;
};

static int kDummyHandleStorage = 0;
constexpr char kMockBufferValue = 0xaa;

LiteRtStatus CreateMyCustomTensorBuffer(
    LiteRtGpuDeviceId device_id, LiteRtGpuQueueId queue_id,
    const LiteRtRankedTensorType* tensor_type,
    LiteRtTensorBufferType buffer_type, size_t bytes, size_t packed_bytes,
    HwMemoryInfoPtr* hw_memory_info) {
  auto memory_info =
      new CustomHwMemoryInfo{.bytes = bytes, .mapped_ptr = nullptr};
  memory_info->memory_handle =
      reinterpret_cast<HwMemoryHandle>(&kDummyHandleStorage);
  *hw_memory_info = memory_info;
  return kLiteRtStatusOk;
}

LiteRtStatus DestroyMyCustomTensorBuffer(HwMemoryInfoPtr hw_memory_info) {
  auto hw_info = reinterpret_cast<CustomHwMemoryInfo*>(hw_memory_info);
  if (hw_info->mapped_ptr) {
    free(hw_info->mapped_ptr);
  }
  delete hw_info;
  return kLiteRtStatusOk;
}

LiteRtStatus UnlockMyCustomTensorBuffer(HwMemoryInfoPtr hw_memory_info) {
  return kLiteRtStatusOk;
}

LiteRtStatus LockMyCustomTensorBuffer(HwMemoryInfoPtr hw_memory_info,
                                      LiteRtTensorBufferLockMode mode,
                                      void** host_memory_ptr) {
  auto hw_info = reinterpret_cast<CustomHwMemoryInfo*>(hw_memory_info);
  if (!hw_info->mapped_ptr) {
    LITERT_LOG(LITERT_INFO, "Allocating mapped ptr for %zu bytes",
               hw_info->bytes);
    hw_info->mapped_ptr = malloc(hw_info->bytes);
  }
  memset(hw_info->mapped_ptr, kMockBufferValue, hw_info->bytes);
  *host_memory_ptr = hw_info->mapped_ptr;
  return kLiteRtStatusOk;
}

TEST(TensorBufferRegistryTest, Basic) {
  LITERT_ASSIGN_OR_ABORT(litert::Environment env,
                         litert::Environment::Create({}));
  litert::internal::TensorBufferRegistry* registry = nullptr;
  LITERT_EXPECT_OK(LiteRtGetTensorBufferRegistry(
      env.Get(), reinterpret_cast<void**>(&registry)));
  litert::internal::CustomTensorBufferHandlers handlers = {
      .create_func = CreateMyCustomTensorBuffer,
      .destroy_func = DestroyMyCustomTensorBuffer,
      .lock_func = LockMyCustomTensorBuffer,
      .unlock_func = UnlockMyCustomTensorBuffer,
  };
  registry->RegisterHandlers(kLiteRtTensorBufferTypeWebGpuBuffer, handlers);

  auto registered_handlers =
      registry->GetCustomHandlers(kLiteRtTensorBufferTypeWebGpuBuffer);
  EXPECT_TRUE(registered_handlers);

  constexpr const LiteRtRankedTensorType kTensorType = {
      /*.element_type=*/kLiteRtElementTypeInt32, litert::BuildLayout({8})};
  LITERT_ASSIGN_OR_ABORT(
      auto tensor_buffer,
      LiteRtTensorBufferT::CreateManaged(
          env.Get(), kLiteRtTensorBufferTypeWebGpuBuffer, kTensorType, 32));

  LITERT_ASSIGN_OR_ABORT(auto custom_buffer, tensor_buffer->GetCustomBuffer());
  EXPECT_EQ(custom_buffer->hw_buffer_handle(), &kDummyHandleStorage);

  LITERT_ASSIGN_OR_ABORT(auto mapped_ptr,
                         tensor_buffer->Lock(kLiteRtTensorBufferLockModeRead));
  char* mapped_ptr_char = reinterpret_cast<char*>(mapped_ptr);
  for (int i = 0; i < 32; ++i) {
    EXPECT_EQ(mapped_ptr_char[i], kMockBufferValue);
  }
  EXPECT_TRUE(tensor_buffer->Unlock());
}

TEST(TensorBufferRegistryTest, RegistryOwnership) {
  LITERT_ASSIGN_OR_ABORT(litert::Environment env,
                         litert::Environment::Create({}));
  litert::internal::TensorBufferRegistry* registry = nullptr;
  LITERT_EXPECT_OK(LiteRtGetTensorBufferRegistry(
      env.Get(), reinterpret_cast<void**>(&registry)));
  auto handlers =
      std::make_unique<litert::internal::CustomTensorBufferHandlers>();
  handlers->create_func = CreateMyCustomTensorBuffer;
  handlers->destroy_func = DestroyMyCustomTensorBuffer;
  handlers->lock_func = LockMyCustomTensorBuffer;
  handlers->unlock_func = UnlockMyCustomTensorBuffer;
  registry->RegisterHandlers(kLiteRtTensorBufferTypeWebGpuBuffer, *handlers);
  // Reset the handlers in the caller side to check the if registry copied them
  // properly.
  handlers.reset();

  auto registered_handlers =
      registry->GetCustomHandlers(kLiteRtTensorBufferTypeWebGpuBuffer);
  EXPECT_TRUE(registered_handlers);

  constexpr const LiteRtRankedTensorType kTensorType = {
      /*.element_type=*/kLiteRtElementTypeInt32, litert::BuildLayout({8})};
  LITERT_ASSIGN_OR_ABORT(
      auto tensor_buffer,
      LiteRtTensorBufferT::CreateManaged(
          env.Get(), kLiteRtTensorBufferTypeWebGpuBuffer, kTensorType, 32));

  LITERT_ASSIGN_OR_ABORT(auto custom_buffer, tensor_buffer->GetCustomBuffer());
  EXPECT_EQ(custom_buffer->hw_buffer_handle(), &kDummyHandleStorage);

  LITERT_ASSIGN_OR_ABORT(auto mapped_ptr,
                         tensor_buffer->Lock(kLiteRtTensorBufferLockModeRead));
  char* mapped_ptr_char = reinterpret_cast<char*>(mapped_ptr);
  for (int i = 0; i < 32; ++i) {
    EXPECT_EQ(mapped_ptr_char[i], kMockBufferValue);
  }
  EXPECT_TRUE(tensor_buffer->Unlock());
}

struct CopyTestMemoryInfo : public HwMemoryInfo {
  void* data;
  size_t bytes;
};

int g_copy_test_lock_count = 0;
int g_copy_test_copy_count = 0;

LiteRtStatus CreateCopyTestBuffer(LiteRtGpuDeviceId device_id,
                                  LiteRtGpuQueueId queue_id,
                                  const LiteRtRankedTensorType* tensor_type,
                                  LiteRtTensorBufferType buffer_type,
                                  size_t bytes, size_t packed_bytes,
                                  HwMemoryInfoPtr* hw_memory_info) {
  auto* info =
      new CopyTestMemoryInfo{.data = std::calloc(bytes, 1), .bytes = bytes};
  info->memory_handle = info->data;
  *hw_memory_info = info;
  return kLiteRtStatusOk;
}

LiteRtStatus DestroyCopyTestBuffer(HwMemoryInfoPtr hw_memory_info) {
  auto* info = static_cast<CopyTestMemoryInfo*>(hw_memory_info);
  std::free(info->data);
  delete info;
  return kLiteRtStatusOk;
}

LiteRtStatus LockCopyTestBuffer(HwMemoryInfoPtr hw_memory_info,
                                LiteRtTensorBufferLockMode mode,
                                void** host_memory_ptr) {
  ++g_copy_test_lock_count;
  *host_memory_ptr = static_cast<CopyTestMemoryInfo*>(hw_memory_info)->data;
  return kLiteRtStatusOk;
}

LiteRtStatus UnlockCopyTestBuffer(HwMemoryInfoPtr hw_memory_info) {
  return kLiteRtStatusOk;
}

LiteRtStatus CopyTestBufferData(HwMemoryInfoPtr dst_memory_info,
                                HwMemoryInfoPtr src_memory_info) {
  auto* dst = static_cast<CopyTestMemoryInfo*>(dst_memory_info);
  auto* src = static_cast<CopyTestMemoryInfo*>(src_memory_info);
  if (dst->bytes < src->bytes) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  ++g_copy_test_copy_count;
  std::memcpy(dst->data, src->data, src->bytes);
  return kLiteRtStatusOk;
}

TEST(TensorBufferRegistryTest, CopyFromHostMemoryAndSelf) {
  LITERT_ASSIGN_OR_ABORT(litert::Environment env,
                         litert::Environment::Create({}));
  constexpr LiteRtRankedTensorType kTensorType = {
      /*.element_type=*/kLiteRtElementTypeInt32, litert::BuildLayout({4})};
  constexpr int kInput[4] = {10, 20, 30, 40};

  LITERT_ASSIGN_OR_ABORT(
      auto src, LiteRtTensorBufferT::CreateManaged(
                    env.Get(), kLiteRtTensorBufferTypeHostMemory, kTensorType,
                    sizeof(kInput)));
  LITERT_ASSIGN_OR_ABORT(
      auto dst, LiteRtTensorBufferT::CreateManaged(
                    env.Get(), kLiteRtTensorBufferTypeHostMemory, kTensorType,
                    sizeof(kInput)));

  LITERT_ASSIGN_OR_ABORT(void* src_ptr,
                         src->Lock(kLiteRtTensorBufferLockModeWrite));
  std::memcpy(src_ptr, kInput, sizeof(kInput));
  LITERT_EXPECT_OK(src->Unlock());

  LITERT_EXPECT_OK(dst->CopyFrom(*src));
  LITERT_EXPECT_OK(dst->CopyFrom(*dst));

  LITERT_ASSIGN_OR_ABORT(void* dst_ptr,
                         dst->Lock(kLiteRtTensorBufferLockModeRead));
  EXPECT_EQ(std::memcmp(dst_ptr, kInput, sizeof(kInput)), 0);
  LITERT_EXPECT_OK(dst->Unlock());
}

TEST(TensorBufferRegistryTest, CopyFromCustomBufferUsesCopyHandler) {
  LITERT_ASSIGN_OR_ABORT(litert::Environment env,
                         litert::Environment::Create({}));
  litert::internal::TensorBufferRegistry* registry = nullptr;
  LITERT_EXPECT_OK(LiteRtGetTensorBufferRegistry(
      env.Get(), reinterpret_cast<void**>(&registry)));
  const litert::internal::CustomTensorBufferHandlers handlers = {
      .create_func = CreateCopyTestBuffer,
      .destroy_func = DestroyCopyTestBuffer,
      .lock_func = LockCopyTestBuffer,
      .unlock_func = UnlockCopyTestBuffer,
      .copy_func = CopyTestBufferData,
  };
  LITERT_EXPECT_OK(registry->RegisterHandlers(
      kLiteRtTensorBufferTypeUserCustomBuffer, handlers));
  // Re-registering identical handlers including copy_func is a no-op.
  LITERT_EXPECT_OK(registry->RegisterHandlers(
      kLiteRtTensorBufferTypeUserCustomBuffer, handlers));

  constexpr LiteRtRankedTensorType kTensorType = {
      /*.element_type=*/kLiteRtElementTypeInt32, litert::BuildLayout({4})};
  constexpr int kInput[4] = {1, 2, 3, 4};

  LITERT_ASSIGN_OR_ABORT(auto src,
                         LiteRtTensorBufferT::CreateManaged(
                             env.Get(), kLiteRtTensorBufferTypeUserCustomBuffer,
                             kTensorType, sizeof(kInput)));
  LITERT_ASSIGN_OR_ABORT(auto dst,
                         LiteRtTensorBufferT::CreateManaged(
                             env.Get(), kLiteRtTensorBufferTypeUserCustomBuffer,
                             kTensorType, sizeof(kInput)));
  LITERT_ASSIGN_OR_ABORT(
      auto host, LiteRtTensorBufferT::CreateManaged(
                     env.Get(), kLiteRtTensorBufferTypeHostMemory, kTensorType,
                     sizeof(kInput)));

  LITERT_ASSIGN_OR_ABORT(void* src_ptr,
                         src->Lock(kLiteRtTensorBufferLockModeWrite));
  std::memcpy(src_ptr, kInput, sizeof(kInput));
  LITERT_EXPECT_OK(src->Unlock());

  g_copy_test_lock_count = 0;
  g_copy_test_copy_count = 0;
  LITERT_EXPECT_OK(dst->CopyFrom(*src));
  EXPECT_EQ(g_copy_test_copy_count, 1);
  EXPECT_EQ(g_copy_test_lock_count, 0);

  LITERT_ASSIGN_OR_ABORT(void* dst_ptr,
                         dst->Lock(kLiteRtTensorBufferLockModeRead));
  EXPECT_EQ(std::memcmp(dst_ptr, kInput, sizeof(kInput)), 0);
  LITERT_EXPECT_OK(dst->Unlock());

  litert::Expected<void> custom_to_host = host->CopyFrom(*src);
  ASSERT_FALSE(custom_to_host.HasValue());
  EXPECT_EQ(custom_to_host.Error().Status(), kLiteRtStatusErrorUnsupported);
  litert::Expected<void> host_to_custom = dst->CopyFrom(*host);
  ASSERT_FALSE(host_to_custom.HasValue());
  EXPECT_EQ(host_to_custom.Error().Status(), kLiteRtStatusErrorUnsupported);
}

TEST(TensorBufferRegistryTest, CopyFromCustomBufferWithoutHandlerUnsupported) {
  LITERT_ASSIGN_OR_ABORT(litert::Environment env,
                         litert::Environment::Create({}));
  litert::internal::TensorBufferRegistry* registry = nullptr;
  LITERT_EXPECT_OK(LiteRtGetTensorBufferRegistry(
      env.Get(), reinterpret_cast<void**>(&registry)));
  const litert::internal::CustomTensorBufferHandlers handlers = {
      .create_func = CreateCopyTestBuffer,
      .destroy_func = DestroyCopyTestBuffer,
      .lock_func = LockCopyTestBuffer,
      .unlock_func = UnlockCopyTestBuffer,
  };
  LITERT_EXPECT_OK(registry->RegisterHandlers(
      kLiteRtTensorBufferTypeUserCustomBuffer, handlers));

  constexpr LiteRtRankedTensorType kTensorType = {
      /*.element_type=*/kLiteRtElementTypeInt32, litert::BuildLayout({4})};
  LITERT_ASSIGN_OR_ABORT(
      auto src,
      LiteRtTensorBufferT::CreateManaged(
          env.Get(), kLiteRtTensorBufferTypeUserCustomBuffer, kTensorType, 16));
  LITERT_ASSIGN_OR_ABORT(
      auto dst,
      LiteRtTensorBufferT::CreateManaged(
          env.Get(), kLiteRtTensorBufferTypeUserCustomBuffer, kTensorType, 16));

  litert::Expected<void> result = dst->CopyFrom(*src);
  ASSERT_FALSE(result.HasValue());
  EXPECT_EQ(result.Error().Status(), kLiteRtStatusErrorUnsupported);
}

TEST(TensorBufferRegistryTest, CopyFromRejectsLockedAndMismatchedBuffers) {
  LITERT_ASSIGN_OR_ABORT(litert::Environment env,
                         litert::Environment::Create({}));
  constexpr LiteRtRankedTensorType kInt4Type = {
      /*.element_type=*/kLiteRtElementTypeInt32, litert::BuildLayout({4})};
  constexpr LiteRtRankedTensorType kFloat4Type = {
      /*.element_type=*/kLiteRtElementTypeFloat32, litert::BuildLayout({4})};
  constexpr LiteRtRankedTensorType kInt2Type = {
      /*.element_type=*/kLiteRtElementTypeInt32, litert::BuildLayout({2})};

  LITERT_ASSIGN_OR_ABORT(
      auto int4_a,
      LiteRtTensorBufferT::CreateManaged(
          env.Get(), kLiteRtTensorBufferTypeHostMemory, kInt4Type, 16));
  LITERT_ASSIGN_OR_ABORT(
      auto int4_b,
      LiteRtTensorBufferT::CreateManaged(
          env.Get(), kLiteRtTensorBufferTypeHostMemory, kInt4Type, 16));
  LITERT_ASSIGN_OR_ABORT(
      auto float4,
      LiteRtTensorBufferT::CreateManaged(
          env.Get(), kLiteRtTensorBufferTypeHostMemory, kFloat4Type, 16));
  LITERT_ASSIGN_OR_ABORT(
      auto int2,
      LiteRtTensorBufferT::CreateManaged(
          env.Get(), kLiteRtTensorBufferTypeHostMemory, kInt2Type, 8));

  litert::Expected<void> dtype_mismatch = int4_a->CopyFrom(*float4);
  ASSERT_FALSE(dtype_mismatch.HasValue());
  EXPECT_EQ(dtype_mismatch.Error().Status(), kLiteRtStatusErrorInvalidArgument);

  litert::Expected<void> shape_mismatch = int4_a->CopyFrom(*int2);
  ASSERT_FALSE(shape_mismatch.HasValue());
  EXPECT_EQ(shape_mismatch.Error().Status(), kLiteRtStatusErrorInvalidArgument);

  ASSERT_TRUE(int4_a->Lock(kLiteRtTensorBufferLockModeRead).HasValue());
  litert::Expected<void> src_locked = int4_b->CopyFrom(*int4_a);
  ASSERT_FALSE(src_locked.HasValue());
  EXPECT_EQ(src_locked.Error().Status(), kLiteRtStatusErrorRuntimeFailure);
  LITERT_EXPECT_OK(int4_a->Unlock());

  ASSERT_TRUE(int4_b->Lock(kLiteRtTensorBufferLockModeWrite).HasValue());
  litert::Expected<void> dst_locked = int4_b->CopyFrom(*int4_a);
  ASSERT_FALSE(dst_locked.HasValue());
  EXPECT_EQ(dst_locked.Error().Status(), kLiteRtStatusErrorRuntimeFailure);
  LITERT_EXPECT_OK(int4_b->Unlock());
}

TEST(TensorBufferRegistryTest, RegisterHandlersFromDefValidatesAndUsesAbiSize) {
  LiteRtCustomTensorBufferHandlersDef def = {};
  def.abi_header = {
      .struct_size = sizeof(LiteRtCustomTensorBufferHandlersDef_V1),
      .major_version = 1,
      .minor_version = 1,
      .reserved = 0,
  };
  def.create_func = CreateCopyTestBuffer;
  def.destroy_func = DestroyCopyTestBuffer;
  def.lock_func = LockCopyTestBuffer;
  def.unlock_func = UnlockCopyTestBuffer;
  def.copy_func = CopyTestBufferData;

  EXPECT_EQ(LiteRtRegisterTensorBufferHandlersFromDef(
                /*env=*/nullptr, kLiteRtTensorBufferTypeUserCustomBuffer,
                kLiteRtEnvOptionTagNull, kLiteRtEnvOptionTagNull, &def),
            kLiteRtStatusErrorInvalidArgument);

  LITERT_ASSIGN_OR_ABORT(litert::Environment env,
                         litert::Environment::Create({}));
  EXPECT_EQ(LiteRtRegisterTensorBufferHandlersFromDef(
                env.Get(), kLiteRtTensorBufferTypeUserCustomBuffer,
                kLiteRtEnvOptionTagNull, kLiteRtEnvOptionTagNull,
                /*def=*/nullptr),
            kLiteRtStatusErrorInvalidArgument);

  LiteRtCustomTensorBufferHandlersDef wrong_major = def;
  wrong_major.abi_header.major_version = 2;
  EXPECT_EQ(LiteRtRegisterTensorBufferHandlersFromDef(
                env.Get(), kLiteRtTensorBufferTypeUserCustomBuffer,
                kLiteRtEnvOptionTagNull, kLiteRtEnvOptionTagNull, &wrong_major),
            kLiteRtStatusErrorWrongVersion);

  LiteRtCustomTensorBufferHandlersDef missing_create = def;
  missing_create.create_func = nullptr;
  EXPECT_EQ(
      LiteRtRegisterTensorBufferHandlersFromDef(
          env.Get(), kLiteRtTensorBufferTypeUserCustomBuffer,
          kLiteRtEnvOptionTagNull, kLiteRtEnvOptionTagNull, &missing_create),
      kLiteRtStatusErrorInvalidArgument);

  LiteRtCustomTensorBufferHandlersDef missing_destroy = def;
  missing_destroy.destroy_func = nullptr;
  EXPECT_EQ(
      LiteRtRegisterTensorBufferHandlersFromDef(
          env.Get(), kLiteRtTensorBufferTypeUserCustomBuffer,
          kLiteRtEnvOptionTagNull, kLiteRtEnvOptionTagNull, &missing_destroy),
      kLiteRtStatusErrorInvalidArgument);

  LiteRtCustomTensorBufferHandlersDef missing_lock = def;
  missing_lock.lock_func = nullptr;
  EXPECT_EQ(
      LiteRtRegisterTensorBufferHandlersFromDef(
          env.Get(), kLiteRtTensorBufferTypeUserCustomBuffer,
          kLiteRtEnvOptionTagNull, kLiteRtEnvOptionTagNull, &missing_lock),
      kLiteRtStatusErrorInvalidArgument);

  LiteRtCustomTensorBufferHandlersDef missing_unlock = def;
  missing_unlock.unlock_func = nullptr;
  EXPECT_EQ(
      LiteRtRegisterTensorBufferHandlersFromDef(
          env.Get(), kLiteRtTensorBufferTypeUserCustomBuffer,
          kLiteRtEnvOptionTagNull, kLiteRtEnvOptionTagNull, &missing_unlock),
      kLiteRtStatusErrorInvalidArgument);

  // Legacy struct_size before `copy_func` must ignore out-of-bounds copy_func.
  LiteRtCustomTensorBufferHandlersDef legacy_def = def;
  legacy_def.abi_header.struct_size =
      offsetof(LiteRtCustomTensorBufferHandlersDef_V1, copy_func);
  legacy_def.abi_header.minor_version = 0;
  ASSERT_EQ(LiteRtRegisterTensorBufferHandlersFromDef(
                env.Get(), kLiteRtTensorBufferTypeUserCustomBuffer,
                kLiteRtEnvOptionTagNull, kLiteRtEnvOptionTagNull, &legacy_def),
            kLiteRtStatusOk);

  constexpr LiteRtRankedTensorType kTensorType = {
      /*.element_type=*/kLiteRtElementTypeInt32, litert::BuildLayout({4})};
  LITERT_ASSIGN_OR_ABORT(auto legacy_src,
                         LiteRtTensorBufferT::CreateManaged(
                             env.Get(), kLiteRtTensorBufferTypeUserCustomBuffer,
                             kTensorType, 4 * sizeof(int)));
  LITERT_ASSIGN_OR_ABORT(auto legacy_dst,
                         LiteRtTensorBufferT::CreateManaged(
                             env.Get(), kLiteRtTensorBufferTypeUserCustomBuffer,
                             kTensorType, 4 * sizeof(int)));
  g_copy_test_copy_count = 0;
  litert::Expected<void> legacy_copy = legacy_dst->CopyFrom(*legacy_src);
  ASSERT_FALSE(legacy_copy.HasValue());
  EXPECT_EQ(legacy_copy.Error().Status(), kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(g_copy_test_copy_count, 0);

  // Full V1.1 struct_size registers and invokes `copy_func`.
  LITERT_ASSIGN_OR_ABORT(litert::Environment env_v1_1,
                         litert::Environment::Create({}));
  ASSERT_EQ(LiteRtRegisterTensorBufferHandlersFromDef(
                env_v1_1.Get(), kLiteRtTensorBufferTypeUserCustomBuffer,
                kLiteRtEnvOptionTagNull, kLiteRtEnvOptionTagNull, &def),
            kLiteRtStatusOk);
  LITERT_ASSIGN_OR_ABORT(
      auto src, LiteRtTensorBufferT::CreateManaged(
                    env_v1_1.Get(), kLiteRtTensorBufferTypeUserCustomBuffer,
                    kTensorType, 4 * sizeof(int)));
  LITERT_ASSIGN_OR_ABORT(
      auto dst, LiteRtTensorBufferT::CreateManaged(
                    env_v1_1.Get(), kLiteRtTensorBufferTypeUserCustomBuffer,
                    kTensorType, 4 * sizeof(int)));
  g_copy_test_copy_count = 0;
  LITERT_EXPECT_OK(dst->CopyFrom(*src));
  EXPECT_EQ(g_copy_test_copy_count, 1);
}

}  // namespace
