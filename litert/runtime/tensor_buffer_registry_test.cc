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
#include <optional>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "litert/c/internal/litert_logging.h"
#include "litert/c/internal/litert_tensor_buffer_registry.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_layout.h"
#include "litert/cc/litert_macros.h"
#include "litert/runtime/tensor_buffer.h"
#include "litert/test/matchers.h"

namespace {

struct CustomHwMemoryInfo : public HwMemoryInfo {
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

LiteRtStatus CreateMyEndpointAwareCustomTensorBuffer(
    LiteRtGpuDeviceId, LiteRtGpuQueueId,
    const LiteRtCustomTensorBufferEndpoint*, size_t,
    const LiteRtRankedTensorType*, LiteRtTensorBufferType, size_t, size_t,
    HwMemoryInfoPtr*) {
  return kLiteRtStatusErrorUnsupported;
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

TEST(TensorBufferRegistryTest, EndpointAwareRegistration) {
  LITERT_ASSIGN_OR_ABORT(litert::Environment env,
                         litert::Environment::Create({}));
  constexpr LiteRtTensorBufferType kEndpointAwareType =
      static_cast<LiteRtTensorBufferType>(101);

  LITERT_EXPECT_OK(litert::internal::RegisterTensorBufferHandlersV2(
      env.Get(), kEndpointAwareType,
      CreateMyEndpointAwareCustomTensorBuffer, DestroyMyCustomTensorBuffer,
      LockMyCustomTensorBuffer, UnlockMyCustomTensorBuffer,
      /*clear_func=*/nullptr, kLiteRtEnvOptionTagNull,
      kLiteRtEnvOptionTagNull));

  litert::internal::TensorBufferRegistry* registry = nullptr;
  LITERT_EXPECT_OK(LiteRtGetTensorBufferRegistry(
      env.Get(), reinterpret_cast<void**>(&registry)));
  LITERT_ASSIGN_OR_ABORT(
      auto handlers, registry->GetCustomHandlers(kEndpointAwareType));
  EXPECT_EQ(handlers.create_func, nullptr);
  EXPECT_EQ(handlers.create_func_v2,
            CreateMyEndpointAwareCustomTensorBuffer);
  EXPECT_EQ(handlers.destroy_func, DestroyMyCustomTensorBuffer);
  EXPECT_EQ(handlers.lock_func, LockMyCustomTensorBuffer);
  EXPECT_EQ(handlers.unlock_func, UnlockMyCustomTensorBuffer);

  constexpr LiteRtRankedTensorType kTensorType = {
      /*.element_type=*/kLiteRtElementTypeInt32, litert::BuildLayout({8})};
  auto non_contextual = LiteRtTensorBufferT::CreateManaged(
      env.Get(), kEndpointAwareType, kTensorType, 32);
  ASSERT_FALSE(non_contextual);
  EXPECT_EQ(non_contextual.Error().Status(),
            kLiteRtStatusErrorUnsupported);
}

// Records the arguments of the last endpoint-aware create call.
struct EndpointCreateRecord {
  int calls = 0;
  std::vector<LiteRtCustomTensorBufferEndpoint> endpoints;
  size_t bytes = 0;
  size_t packed_bytes = 0;
  LiteRtStatus status = kLiteRtStatusOk;
};
EndpointCreateRecord g_endpoint_create;

LiteRtStatus RecordingEndpointAwareCreate(
    LiteRtGpuDeviceId, LiteRtGpuQueueId,
    const LiteRtCustomTensorBufferEndpoint* endpoints, size_t num_endpoints,
    const LiteRtRankedTensorType*, LiteRtTensorBufferType, size_t bytes,
    size_t packed_bytes, HwMemoryInfoPtr* hw_memory_info) {
  ++g_endpoint_create.calls;
  g_endpoint_create.endpoints.assign(endpoints, endpoints + num_endpoints);
  g_endpoint_create.bytes = bytes;
  g_endpoint_create.packed_bytes = packed_bytes;
  if (g_endpoint_create.status != kLiteRtStatusOk) {
    return g_endpoint_create.status;
  }
  auto memory_info =
      new CustomHwMemoryInfo{.bytes = bytes, .mapped_ptr = nullptr};
  memory_info->memory_handle =
      reinterpret_cast<HwMemoryHandle>(&kDummyHandleStorage);
  *hw_memory_info = memory_info;
  return kLiteRtStatusOk;
}

class EndpointAwareAllocTest : public testing::Test {
 protected:
  static constexpr LiteRtTensorBufferType kEndpointAwareType =
      static_cast<LiteRtTensorBufferType>(102);
  static constexpr LiteRtRankedTensorType kTensorType = {
      /*.element_type=*/kLiteRtElementTypeInt32, litert::BuildLayout({8})};

  void SetUp() override {
    g_endpoint_create = EndpointCreateRecord();
    LITERT_ASSIGN_OR_ABORT(auto env, litert::Environment::Create({}));
    env_.emplace(std::move(env));
    LITERT_EXPECT_OK(litert::internal::RegisterTensorBufferHandlersV2(
        env_->Get(), kEndpointAwareType, RecordingEndpointAwareCreate,
        DestroyMyCustomTensorBuffer, LockMyCustomTensorBuffer,
        UnlockMyCustomTensorBuffer, /*clear_func=*/nullptr,
        kLiteRtEnvOptionTagNull, kLiteRtEnvOptionTagNull));
  }

  std::optional<litert::Environment> env_;
  int invocation_a_ = 0;
  int invocation_b_ = 0;
};

TEST_F(EndpointAwareAllocTest, PassesEveryEndpointToVendor) {
  const std::vector<LiteRtCustomTensorBufferEndpoint> endpoints = {
      {&invocation_a_, /*io_index=*/0, kLiteRtCustomTensorBufferOutput},
      {&invocation_b_, /*io_index=*/3, kLiteRtCustomTensorBufferInput},
  };

  LITERT_ASSIGN_OR_ABORT(
      auto tensor_buffer,
      LiteRtTensorBufferT::CreateManagedCustomTensorBufferV2(
          env_->Get(), endpoints, kTensorType, kEndpointAwareType, 32));

  EXPECT_EQ(g_endpoint_create.calls, 1);
  EXPECT_EQ(g_endpoint_create.bytes, 32);
  EXPECT_EQ(g_endpoint_create.packed_bytes, 32);
  ASSERT_EQ(g_endpoint_create.endpoints.size(), 2);
  for (size_t i = 0; i < endpoints.size(); ++i) {
    EXPECT_EQ(g_endpoint_create.endpoints[i].invocation_context,
              endpoints[i].invocation_context);
    EXPECT_EQ(g_endpoint_create.endpoints[i].io_index, endpoints[i].io_index);
    EXPECT_EQ(g_endpoint_create.endpoints[i].io_type, endpoints[i].io_type);
  }
  EXPECT_EQ(tensor_buffer->buffer_type(), kEndpointAwareType);
  LITERT_ASSIGN_OR_ABORT(auto custom_buffer, tensor_buffer->GetCustomBuffer());
  EXPECT_EQ(custom_buffer->hw_buffer_handle(), &kDummyHandleStorage);
}

TEST_F(EndpointAwareAllocTest, VendorUnsupportedIsReturnedAsUnsupported) {
  g_endpoint_create.status = kLiteRtStatusErrorUnsupported;
  const std::vector<LiteRtCustomTensorBufferEndpoint> endpoints = {
      {&invocation_a_, 0, kLiteRtCustomTensorBufferInput}};

  auto result = LiteRtTensorBufferT::CreateManagedCustomTensorBufferV2(
      env_->Get(), endpoints, kTensorType, kEndpointAwareType, 32);

  ASSERT_FALSE(result);
  EXPECT_EQ(result.Error().Status(), kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(g_endpoint_create.calls, 1);
}

TEST_F(EndpointAwareAllocTest, EmptyEndpointsAreRejectedWithoutCallingVendor) {
  auto result = LiteRtTensorBufferT::CreateManagedCustomTensorBufferV2(
      env_->Get(), {}, kTensorType, kEndpointAwareType, 32);

  ASSERT_FALSE(result);
  EXPECT_EQ(result.Error().Status(), kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(g_endpoint_create.calls, 0);
}

TEST_F(EndpointAwareAllocTest, V1OnlyHandlerIsUnsupported) {
  constexpr LiteRtTensorBufferType kV1OnlyType =
      static_cast<LiteRtTensorBufferType>(103);
  litert::internal::TensorBufferRegistry* registry = nullptr;
  LITERT_EXPECT_OK(LiteRtGetTensorBufferRegistry(
      env_->Get(), reinterpret_cast<void**>(&registry)));
  litert::internal::CustomTensorBufferHandlers handlers = {
      .create_func = CreateMyCustomTensorBuffer,
      .destroy_func = DestroyMyCustomTensorBuffer,
      .lock_func = LockMyCustomTensorBuffer,
      .unlock_func = UnlockMyCustomTensorBuffer,
  };
  LITERT_EXPECT_OK(registry->RegisterHandlers(kV1OnlyType, handlers));
  const std::vector<LiteRtCustomTensorBufferEndpoint> endpoints = {
      {&invocation_a_, 0, kLiteRtCustomTensorBufferInput}};

  auto result = LiteRtTensorBufferT::CreateManagedCustomTensorBufferV2(
      env_->Get(), endpoints, kTensorType, kV1OnlyType, 32);

  ASSERT_FALSE(result);
  EXPECT_EQ(result.Error().Status(), kLiteRtStatusErrorUnsupported);
}

TEST_F(EndpointAwareAllocTest, UnregisteredTypeIsNotFound) {
  const std::vector<LiteRtCustomTensorBufferEndpoint> endpoints = {
      {&invocation_a_, 0, kLiteRtCustomTensorBufferInput}};

  auto result = LiteRtTensorBufferT::CreateManagedCustomTensorBufferV2(
      env_->Get(), endpoints, kTensorType,
      static_cast<LiteRtTensorBufferType>(104), 32);

  ASSERT_FALSE(result);
  EXPECT_EQ(result.Error().Status(), kLiteRtStatusErrorNotFound);
}

}  // namespace
