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

#include "litert/runtime/external_litert_buffer_context.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "litert/c/internal/litert_tensor_buffer_registry.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_macros.h"
#include "litert/runtime/tensor_buffer.h"
#include "litert/runtime/tensor_identifier.h"
#include "litert/test/matchers.h"
#include "tflite/c/common.h"

namespace {

constexpr LiteRtTensorBufferType kEndpointAwareType =
    static_cast<LiteRtTensorBufferType>(101);
constexpr size_t kBufferBytes = 32;

// Records the arguments of the last endpoint-aware create call. The returned
// buffer wraps no real memory, so tests only inspect type and creation.
struct CreateRecord {
  int calls = 0;
  std::vector<LiteRtCustomTensorBufferEndpoint> endpoints;
  LiteRtStatus status = kLiteRtStatusOk;
};
CreateRecord g_create;

LiteRtStatus RecordingCreate(LiteRtGpuDeviceId, LiteRtGpuQueueId,
                             const LiteRtCustomTensorBufferEndpoint* endpoints,
                             size_t num_endpoints,
                             const LiteRtRankedTensorType*,
                             LiteRtTensorBufferType, size_t, size_t,
                             HwMemoryInfoPtr* hw_memory_info) {
  ++g_create.calls;
  g_create.endpoints.assign(endpoints, endpoints + num_endpoints);
  if (g_create.status != kLiteRtStatusOk) {
    return g_create.status;
  }
  *hw_memory_info = new HwMemoryInfo();
  return kLiteRtStatusOk;
}

LiteRtStatus DestroyBuffer(HwMemoryInfoPtr hw_memory_info) {
  delete hw_memory_info;
  return kLiteRtStatusOk;
}

LiteRtStatus LockBuffer(HwMemoryInfoPtr, LiteRtTensorBufferLockMode, void**) {
  return kLiteRtStatusErrorUnsupported;
}

LiteRtStatus UnlockBuffer(HwMemoryInfoPtr) { return kLiteRtStatusOk; }

class ExternalBufferContextTest : public testing::Test {
 protected:
  void SetUp() override {
    g_create = CreateRecord();
    LITERT_ASSIGN_OR_ABORT(auto env, litert::Environment::Create({}));
    env_.emplace(std::move(env));
    LITERT_EXPECT_OK(litert::internal::RegisterTensorBufferHandlersV2(
        env_->Get(), kEndpointAwareType, RecordingCreate, DestroyBuffer,
        LockBuffer, UnlockBuffer, /*clear_func=*/nullptr,
        kLiteRtEnvOptionTagNull, kLiteRtEnvOptionTagNull));

    tensor_.type = kTfLiteInt32;
    tensor_.dims = TfLiteIntArrayCreate(1);
    tensor_.dims->data[0] = 8;
    tensor_.bytes = kBufferBytes;

    // The test uses a single tensor, so every lookup maps to the same id.
    context_ = std::make_unique<LiteRtExternalLiteRtBufferContextT>(
        env_->Get(), [](const TfLiteOpaqueTensor*) {
          return litert::internal::TfLiteTensorIdentifier{0, 0};
        });

    const LiteRtTensorBufferType types[] = {
        kEndpointAwareType, kLiteRtTensorBufferTypeHostMemory};
    LiteRtTensorBufferRequirements requirements = nullptr;
    LITERT_EXPECT_OK(LiteRtCreateTensorBufferRequirements(
        2, types, kBufferBytes, /*num_strides=*/0, /*strides=*/nullptr,
        &requirements));
    LITERT_EXPECT_OK(context_->RegisterBufferRequirements(
        opaque_tensor(), LiteRtTensorBufferRequirementsPtr(requirements)));
  }

  void TearDown() override { TfLiteIntArrayFree(tensor_.dims); }

  const TfLiteOpaqueTensor* opaque_tensor() const {
    return reinterpret_cast<const TfLiteOpaqueTensor*>(&tensor_);
  }

  void AddEndpoint(void* invocation, int io_index,
                   LiteRtCustomTensorBufferIoType io_type) {
    context_->RegisterDispatchCustomBufferEndpoint(opaque_tensor(), invocation,
                                                   io_index, io_type);
  }

  std::optional<litert::Environment> env_;
  TfLiteTensor tensor_ = {};
  std::unique_ptr<LiteRtExternalLiteRtBufferContextT> context_;
  int invocation_a_ = 0;
  int invocation_b_ = 0;
};

TEST_F(ExternalBufferContextTest, NoEndpointsUsesNormalAllocation) {
  LITERT_ASSIGN_OR_ABORT(auto buffer,
                         context_->CreateBufferForTensor(opaque_tensor()));

  EXPECT_EQ(g_create.calls, 0);
  EXPECT_EQ(buffer->buffer_type(), kLiteRtTensorBufferTypeHostMemory);
}

TEST_F(ExternalBufferContextTest, EndpointsAreForwardedToVendor) {
  AddEndpoint(&invocation_a_, 0, kLiteRtCustomTensorBufferOutput);
  AddEndpoint(&invocation_b_, 2, kLiteRtCustomTensorBufferInput);

  LITERT_ASSIGN_OR_ABORT(auto buffer,
                         context_->CreateBufferForTensor(opaque_tensor()));

  EXPECT_EQ(buffer->buffer_type(), kEndpointAwareType);
  ASSERT_EQ(g_create.calls, 1);
  ASSERT_EQ(g_create.endpoints.size(), 2);
  EXPECT_EQ(g_create.endpoints[0].invocation_context, &invocation_a_);
  EXPECT_EQ(g_create.endpoints[0].io_index, 0);
  EXPECT_EQ(g_create.endpoints[0].io_type, kLiteRtCustomTensorBufferOutput);
  EXPECT_EQ(g_create.endpoints[1].invocation_context, &invocation_b_);
  EXPECT_EQ(g_create.endpoints[1].io_index, 2);
  EXPECT_EQ(g_create.endpoints[1].io_type, kLiteRtCustomTensorBufferInput);
}

TEST_F(ExternalBufferContextTest, DuplicateEndpointIsRecordedOnce) {
  AddEndpoint(&invocation_a_, 1, kLiteRtCustomTensorBufferInput);
  AddEndpoint(&invocation_a_, 1, kLiteRtCustomTensorBufferInput);

  LITERT_ASSIGN_OR_ABORT(auto buffer,
                         context_->CreateBufferForTensor(opaque_tensor()));

  EXPECT_EQ(g_create.endpoints.size(), 1);
}

TEST_F(ExternalBufferContextTest, InvalidEndpointIsIgnored) {
  AddEndpoint(nullptr, 0, kLiteRtCustomTensorBufferInput);
  AddEndpoint(&invocation_a_, -1, kLiteRtCustomTensorBufferInput);

  LITERT_ASSIGN_OR_ABORT(auto buffer,
                         context_->CreateBufferForTensor(opaque_tensor()));

  EXPECT_EQ(g_create.calls, 0);
  EXPECT_EQ(buffer->buffer_type(), kLiteRtTensorBufferTypeHostMemory);
}

TEST_F(ExternalBufferContextTest, UnregisterRemovesOnlyThatInvocation) {
  AddEndpoint(&invocation_a_, 0, kLiteRtCustomTensorBufferOutput);
  AddEndpoint(&invocation_b_, 2, kLiteRtCustomTensorBufferInput);

  context_->UnregisterDispatchCustomBufferEndpoints(&invocation_a_);
  LITERT_ASSIGN_OR_ABORT(auto buffer,
                         context_->CreateBufferForTensor(opaque_tensor()));

  ASSERT_EQ(g_create.endpoints.size(), 1);
  EXPECT_EQ(g_create.endpoints[0].invocation_context, &invocation_b_);

  context_->UnregisterDispatchCustomBufferEndpoints(&invocation_b_);
  g_create = CreateRecord();
  LITERT_ASSIGN_OR_ABORT(auto fallback,
                         context_->CreateBufferForTensor(opaque_tensor()));
  EXPECT_EQ(g_create.calls, 0);
  EXPECT_EQ(fallback->buffer_type(), kLiteRtTensorBufferTypeHostMemory);
}

TEST_F(ExternalBufferContextTest, VendorUnsupportedFallsBackToNextType) {
  g_create.status = kLiteRtStatusErrorUnsupported;
  AddEndpoint(&invocation_a_, 0, kLiteRtCustomTensorBufferInput);

  LITERT_ASSIGN_OR_ABORT(auto buffer,
                         context_->CreateBufferForTensor(opaque_tensor()));

  EXPECT_EQ(g_create.calls, 1);
  EXPECT_EQ(buffer->buffer_type(), kLiteRtTensorBufferTypeHostMemory);
}

TEST_F(ExternalBufferContextTest, VendorFailureIsNotHidden) {
  g_create.status = kLiteRtStatusErrorRuntimeFailure;
  AddEndpoint(&invocation_a_, 0, kLiteRtCustomTensorBufferInput);

  auto buffer = context_->CreateBufferForTensor(opaque_tensor());

  ASSERT_FALSE(buffer);
  EXPECT_EQ(buffer.Error().Status(), kLiteRtStatusErrorRuntimeFailure);
  EXPECT_EQ(g_create.calls, 1);
}

}  // namespace
