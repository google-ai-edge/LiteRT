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

#include "litert/vendors/samsung/dispatch/litert_dispatch_invocation_context.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/cc/litert_expected.h"
#include "litert/test/matchers.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/samsung/dispatch/enn_manager.h"
#include "litert/vendors/samsung/dispatch/enn_type.h"
#include "litert/vendors/samsung/dispatch/litert_dispatch_device_context.h"

namespace litert::samsung {
namespace {

using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::litert::IsError;

constexpr EnnModelId kTestModelId = 0x1234;

// In-memory fake ENN runtime that records API call order and enforces buffer
// lifecycle state so tests can verify buffers are never left set at close time.
struct FakeEnnRuntime {
  uint32_t num_inputs = 1;
  uint32_t num_outputs = 1;
  EnnReturn set_input_result = ENN_RET_SUCCESS;
  EnnReturn set_output_result = ENN_RET_SUCCESS;
  EnnReturn commit_result = ENN_RET_SUCCESS;
  EnnReturn uncommit_result = ENN_RET_SUCCESS;
  EnnReturn unset_result = ENN_RET_SUCCESS;
  EnnReturn execute_result = ENN_RET_SUCCESS;

  bool has_buffers_set = false;
  bool buffers_set_on_close = false;
  std::vector<std::string> events;

  static FakeEnnRuntime* active;

  FakeEnnRuntime() { active = this; }
  ~FakeEnnRuntime() { active = nullptr; }

  static EnnReturn OpenModelFromMemory(const char* /*va*/,
                                       const uint32_t /*size*/,
                                       EnnModelId* model_id) {
    *model_id = kTestModelId;
    active->events.push_back("OpenModel");
    return ENN_RET_SUCCESS;
  }

  static EnnReturn GetBuffersInfo(const EnnModelId /*model_id*/,
                                  NumberOfBuffersInfo* info) {
    info->n_in_buf = active->num_inputs;
    info->n_out_buf = active->num_outputs;
    return ENN_RET_SUCCESS;
  }

  static EnnReturn SetBufferByIndex(const EnnModelId /*model_id*/,
                                    const enn_buf_dir_e direction,
                                    const uint32_t index,
                                    EnnBufferPtr /*buf*/) {
    const EnnReturn ret = (direction == ENN_DIR_IN) ? active->set_input_result
                                                    : active->set_output_result;
    active->events.push_back(absl::StrFormat(
        "SetBuffer(%s,%u)", direction == ENN_DIR_IN ? "IN" : "OUT", index));
    if (ret == ENN_RET_SUCCESS) {
      active->has_buffers_set = true;
    }
    return ret;
  }

  static EnnReturn BufferCommit(const EnnModelId /*model_id*/) {
    active->events.push_back("Commit");
    return active->commit_result;
  }

  static EnnReturn BufferUncommit(const EnnModelId /*model_id*/) {
    active->events.push_back("Uncommit");
    return active->uncommit_result;
  }

  static EnnReturn UnsetBuffers(const EnnModelId /*model_id*/) {
    active->events.push_back("UnsetBuffers");
    if (active->unset_result == ENN_RET_SUCCESS) {
      active->has_buffers_set = false;
    }
    return active->unset_result;
  }

  static EnnReturn ExecuteModel(const EnnModelId /*model_id*/) {
    active->events.push_back("Execute");
    return active->execute_result;
  }

  static EnnReturn CloseModel(const EnnModelId /*model_id*/) {
    active->buffers_set_on_close = active->has_buffers_set;
    active->events.push_back("CloseModel");
    return ENN_RET_SUCCESS;
  }

  static EnnManager::PublicApi BuildApi() {
    EnnManager::PublicApi api{};
    api.EnnOpenModelFromMemory = &FakeEnnRuntime::OpenModelFromMemory;
    api.EnnGetBuffersInfo = &FakeEnnRuntime::GetBuffersInfo;
    api.EnnSetBufferByIndex = &FakeEnnRuntime::SetBufferByIndex;
    api.EnnBufferCommit = &FakeEnnRuntime::BufferCommit;
    api.EnnBufferUncommit = &FakeEnnRuntime::BufferUncommit;
    api.EnnUnsetBuffers = &FakeEnnRuntime::UnsetBuffers;
    api.EnnExecuteModel = &FakeEnnRuntime::ExecuteModel;
    api.EnnCloseModel = &FakeEnnRuntime::CloseModel;
    return api;
  }
};

FakeEnnRuntime* FakeEnnRuntime::active = nullptr;

litert::Expected<LiteRtDispatchInvocationContextT::UniquePtr> CreateContext(
    EnnManager* enn_manager, LiteRtDispatchDeviceContext device_context,
    int num_inputs, int num_outputs) {
  // Aligned non-FlatBuffer payload so AnalyzeModelLoadStrategy takes the
  // non-header old-format path cleanly under UBSan.
  alignas(8) static constexpr std::array<uint8_t, 16> kDummyBytecode = {
      0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
      0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
  };
  LiteRtMemBuffer bytecode{};
  bytecode.fd = -1;
  bytecode.base_addr = const_cast<uint8_t*>(kDummyBytecode.data());
  bytecode.offset = 0;
  bytecode.size = kDummyBytecode.size();
  bytecode.alloc_base_file_offset = 0;
  return LiteRtDispatchInvocationContextT::Create(
      enn_manager, device_context, kLiteRtDispatchExecutableTypeMlModel,
      &bytecode, "main", num_inputs, num_outputs);
}

TEST(SamsungDispatchInvocationContextTest,
     UnsetsBuffersAndReportsReturnCodeWhenCommitFails) {
  FakeEnnRuntime fake;
  fake.commit_result = ENN_RET_IO;
  auto enn_manager = EnnManager::CreateWithApi(FakeEnnRuntime::BuildApi());
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto device_context, LiteRtDispatchDeviceContextT::Create(
                               /*runtime_context=*/nullptr, enn_manager.get()));

  EnnBuffer in_buf{};
  EnnBuffer out_buf{};
  const LiteRtTensorBufferHandle in_handle =
      device_context->RegisterEnnBuffer(&in_buf);
  const LiteRtTensorBufferHandle out_handle =
      device_context->RegisterEnnBuffer(&out_buf);

  {
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto ctx, CreateContext(enn_manager.get(), device_context.get(),
                                /*num_inputs=*/1, /*num_outputs=*/1));
    LITERT_ASSERT_OK(ctx->AttachInput(0, in_handle));

    auto status = ctx->AttachOutput(0, out_handle);
    EXPECT_THAT(status, IsError(kLiteRtStatusErrorRuntimeFailure));
    EXPECT_THAT(status.Error().Message(), HasSubstr("Fail to commit buffer"));
    EXPECT_THAT(status.Error().Message(),
                HasSubstr(std::to_string(static_cast<int>(ENN_RET_IO))));
    EXPECT_FALSE(fake.has_buffers_set);
  }

  EXPECT_FALSE(fake.buffers_set_on_close);
  EXPECT_THAT(fake.events,
              ElementsAre("OpenModel", "SetBuffer(IN,0)", "SetBuffer(OUT,0)",
                          "Commit", "UnsetBuffers", "CloseModel"));
}

TEST(SamsungDispatchInvocationContextTest,
     ReturnsCommitErrorEvenWhenUnsetBuffersFails) {
  FakeEnnRuntime fake;
  fake.commit_result = ENN_RET_MEM_ERR;
  fake.unset_result = ENN_RET_FAILED;
  auto enn_manager = EnnManager::CreateWithApi(FakeEnnRuntime::BuildApi());
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto device_context, LiteRtDispatchDeviceContextT::Create(
                               /*runtime_context=*/nullptr, enn_manager.get()));

  EnnBuffer in_buf{};
  EnnBuffer out_buf{};
  const LiteRtTensorBufferHandle in_handle =
      device_context->RegisterEnnBuffer(&in_buf);
  const LiteRtTensorBufferHandle out_handle =
      device_context->RegisterEnnBuffer(&out_buf);

  {
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto ctx, CreateContext(enn_manager.get(), device_context.get(),
                                /*num_inputs=*/1, /*num_outputs=*/1));
    LITERT_ASSERT_OK(ctx->AttachInput(0, in_handle));

    auto status = ctx->AttachOutput(0, out_handle);
    EXPECT_THAT(status, IsError(kLiteRtStatusErrorRuntimeFailure));
    EXPECT_THAT(status.Error().Message(),
                HasSubstr(std::to_string(static_cast<int>(ENN_RET_MEM_ERR))));
    EXPECT_TRUE(fake.has_buffers_set);

    // If the earlier unset failed transiently, destruction retries before
    // closing the model.
    fake.unset_result = ENN_RET_SUCCESS;
  }

  EXPECT_FALSE(fake.buffers_set_on_close);
  EXPECT_THAT(
      fake.events,
      ElementsAre("OpenModel", "SetBuffer(IN,0)", "SetBuffer(OUT,0)", "Commit",
                  "UnsetBuffers", "UnsetBuffers", "CloseModel"));
}

TEST(SamsungDispatchInvocationContextTest,
     UnsetsBuffersOnSingleBufferModelWhenCommitFails) {
  FakeEnnRuntime fake;
  fake.num_inputs = 0;
  fake.num_outputs = 1;
  fake.commit_result = ENN_RET_INVAL;
  auto enn_manager = EnnManager::CreateWithApi(FakeEnnRuntime::BuildApi());
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto device_context, LiteRtDispatchDeviceContextT::Create(
                               /*runtime_context=*/nullptr, enn_manager.get()));

  EnnBuffer out_buf{};
  const LiteRtTensorBufferHandle out_handle =
      device_context->RegisterEnnBuffer(&out_buf);

  {
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto ctx, CreateContext(enn_manager.get(), device_context.get(),
                                /*num_inputs=*/0, /*num_outputs=*/1));
    auto status = ctx->AttachOutput(0, out_handle);
    EXPECT_THAT(status, IsError(kLiteRtStatusErrorRuntimeFailure));
    EXPECT_THAT(status.Error().Message(),
                HasSubstr(std::to_string(static_cast<int>(ENN_RET_INVAL))));
  }

  EXPECT_FALSE(fake.buffers_set_on_close);
  EXPECT_THAT(fake.events, ElementsAre("OpenModel", "SetBuffer(OUT,0)",
                                       "Commit", "UnsetBuffers", "CloseModel"));
}

TEST(SamsungDispatchInvocationContextTest,
     AllowsReattachAndInvokeAfterCommitFailure) {
  FakeEnnRuntime fake;
  fake.commit_result = ENN_RET_FAILED;
  auto enn_manager = EnnManager::CreateWithApi(FakeEnnRuntime::BuildApi());
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto device_context, LiteRtDispatchDeviceContextT::Create(
                               /*runtime_context=*/nullptr, enn_manager.get()));

  EnnBuffer in_buf{};
  EnnBuffer out_buf{};
  const LiteRtTensorBufferHandle in_handle =
      device_context->RegisterEnnBuffer(&in_buf);
  const LiteRtTensorBufferHandle out_handle =
      device_context->RegisterEnnBuffer(&out_buf);

  {
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto ctx, CreateContext(enn_manager.get(), device_context.get(),
                                /*num_inputs=*/1, /*num_outputs=*/1));
    LITERT_ASSERT_OK(ctx->AttachInput(0, in_handle));
    EXPECT_THAT(ctx->AttachOutput(0, out_handle),
                IsError(kLiteRtStatusErrorRuntimeFailure));

    // Subsequent retry with valid buffers succeeds.
    fake.commit_result = ENN_RET_SUCCESS;
    LITERT_ASSERT_OK(ctx->AttachInput(0, in_handle));
    LITERT_ASSERT_OK(ctx->AttachOutput(0, out_handle));
    LITERT_ASSERT_OK(ctx->Invoke());
  }

  EXPECT_FALSE(fake.buffers_set_on_close);
  EXPECT_THAT(fake.events,
              ElementsAre("OpenModel", "SetBuffer(IN,0)", "SetBuffer(OUT,0)",
                          "Commit", "UnsetBuffers", "SetBuffer(IN,0)",
                          "SetBuffer(OUT,0)", "Commit", "Execute", "Uncommit",
                          "UnsetBuffers", "CloseModel"));
}

TEST(SamsungDispatchInvocationContextTest, DetachAfterCommitFailureIsNoOp) {
  FakeEnnRuntime fake;
  fake.commit_result = ENN_RET_FAILED;
  auto enn_manager = EnnManager::CreateWithApi(FakeEnnRuntime::BuildApi());
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto device_context, LiteRtDispatchDeviceContextT::Create(
                               /*runtime_context=*/nullptr, enn_manager.get()));

  EnnBuffer in_buf{};
  EnnBuffer out_buf{};
  const LiteRtTensorBufferHandle in_handle =
      device_context->RegisterEnnBuffer(&in_buf);
  const LiteRtTensorBufferHandle out_handle =
      device_context->RegisterEnnBuffer(&out_buf);

  {
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto ctx, CreateContext(enn_manager.get(), device_context.get(),
                                /*num_inputs=*/1, /*num_outputs=*/1));
    LITERT_ASSERT_OK(ctx->AttachInput(0, in_handle));
    EXPECT_THAT(ctx->AttachOutput(0, out_handle),
                IsError(kLiteRtStatusErrorRuntimeFailure));

    // Caller cleanup calling DetachInput/DetachOutput after rollback must not
    // underflow counts or trigger a second EnnUnsetBuffers in the destructor.
    LITERT_ASSERT_OK(ctx->DetachInput(0, in_handle));
    LITERT_ASSERT_OK(ctx->DetachOutput(0, out_handle));
  }

  EXPECT_FALSE(fake.buffers_set_on_close);
  EXPECT_THAT(fake.events,
              ElementsAre("OpenModel", "SetBuffer(IN,0)", "SetBuffer(OUT,0)",
                          "Commit", "UnsetBuffers", "CloseModel"));
}

TEST(SamsungDispatchInvocationContextTest,
     DestructorUnsetsBuffersWhenPartiallyAttached) {
  FakeEnnRuntime fake;
  auto enn_manager = EnnManager::CreateWithApi(FakeEnnRuntime::BuildApi());
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto device_context, LiteRtDispatchDeviceContextT::Create(
                               /*runtime_context=*/nullptr, enn_manager.get()));

  EnnBuffer in_buf{};
  const LiteRtTensorBufferHandle in_handle =
      device_context->RegisterEnnBuffer(&in_buf);

  {
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto ctx, CreateContext(enn_manager.get(), device_context.get(),
                                /*num_inputs=*/1, /*num_outputs=*/1));
    LITERT_ASSERT_OK(ctx->AttachInput(0, in_handle));
  }

  EXPECT_FALSE(fake.buffers_set_on_close);
  EXPECT_THAT(fake.events, ElementsAre("OpenModel", "SetBuffer(IN,0)",
                                       "UnsetBuffers", "CloseModel"));
}

TEST(SamsungDispatchInvocationContextTest,
     DestructorUnsetsBuffersAfterCommitAndDetach) {
  FakeEnnRuntime fake;
  auto enn_manager = EnnManager::CreateWithApi(FakeEnnRuntime::BuildApi());
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto device_context, LiteRtDispatchDeviceContextT::Create(
                               /*runtime_context=*/nullptr, enn_manager.get()));

  EnnBuffer in_buf{};
  EnnBuffer out_buf{};
  const LiteRtTensorBufferHandle in_handle =
      device_context->RegisterEnnBuffer(&in_buf);
  const LiteRtTensorBufferHandle out_handle =
      device_context->RegisterEnnBuffer(&out_buf);

  {
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto ctx, CreateContext(enn_manager.get(), device_context.get(),
                                /*num_inputs=*/1, /*num_outputs=*/1));
    LITERT_ASSERT_OK(ctx->AttachInput(0, in_handle));
    LITERT_ASSERT_OK(ctx->AttachOutput(0, out_handle));
    LITERT_ASSERT_OK(ctx->DetachInput(0, in_handle));
    LITERT_ASSERT_OK(ctx->DetachOutput(0, out_handle));
  }

  EXPECT_FALSE(fake.buffers_set_on_close);
  EXPECT_THAT(fake.events,
              ElementsAre("OpenModel", "SetBuffer(IN,0)", "SetBuffer(OUT,0)",
                          "Commit", "Uncommit", "UnsetBuffers", "CloseModel"));
}

TEST(SamsungDispatchInvocationContextTest,
     DestructorDoesNotUnsetBuffersWhenNothingAttached) {
  FakeEnnRuntime fake;
  auto enn_manager = EnnManager::CreateWithApi(FakeEnnRuntime::BuildApi());
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto device_context, LiteRtDispatchDeviceContextT::Create(
                               /*runtime_context=*/nullptr, enn_manager.get()));

  {
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto ctx, CreateContext(enn_manager.get(), device_context.get(),
                                /*num_inputs=*/1, /*num_outputs=*/1));
  }

  EXPECT_FALSE(fake.buffers_set_on_close);
  EXPECT_THAT(fake.events, ElementsAre("OpenModel", "CloseModel"));
}

TEST(SamsungDispatchInvocationContextTest,
     FailedSetBufferAllowsRetryAndUnsetsEarlierBuffersOnDestroy) {
  FakeEnnRuntime fake;
  fake.set_input_result = ENN_RET_FAILED;
  fake.set_output_result = ENN_RET_FAILED;
  auto enn_manager = EnnManager::CreateWithApi(FakeEnnRuntime::BuildApi());
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto device_context, LiteRtDispatchDeviceContextT::Create(
                               /*runtime_context=*/nullptr, enn_manager.get()));

  EnnBuffer in_buf{};
  EnnBuffer out_buf{};
  const LiteRtTensorBufferHandle in_handle =
      device_context->RegisterEnnBuffer(&in_buf);
  const LiteRtTensorBufferHandle out_handle =
      device_context->RegisterEnnBuffer(&out_buf);

  {
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto ctx, CreateContext(enn_manager.get(), device_context.get(),
                                /*num_inputs=*/1, /*num_outputs=*/1));
    EXPECT_THAT(ctx->AttachInput(0, in_handle),
                IsError(kLiteRtStatusErrorRuntimeFailure));

    // Retrying input attach succeeds because failed set left the slot empty.
    fake.set_input_result = ENN_RET_SUCCESS;
    LITERT_ASSERT_OK(ctx->AttachInput(0, in_handle));

    // Failing output set leaves the context in kPartialAttach, so destruction
    // must still unset the attached input buffer before closing the model.
    EXPECT_THAT(ctx->AttachOutput(0, out_handle),
                IsError(kLiteRtStatusErrorRuntimeFailure));
  }

  EXPECT_FALSE(fake.buffers_set_on_close);
  EXPECT_THAT(fake.events,
              ElementsAre("OpenModel", "SetBuffer(IN,0)", "SetBuffer(IN,0)",
                          "SetBuffer(OUT,0)", "UnsetBuffers", "CloseModel"));
}

TEST(SamsungDispatchInvocationContextTest,
     SuccessfulCommitAndInvokeUncommitsUnsetsAndClosesModel) {
  FakeEnnRuntime fake;
  auto enn_manager = EnnManager::CreateWithApi(FakeEnnRuntime::BuildApi());
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto device_context, LiteRtDispatchDeviceContextT::Create(
                               /*runtime_context=*/nullptr, enn_manager.get()));

  EnnBuffer in_buf{};
  EnnBuffer out_buf{};
  const LiteRtTensorBufferHandle in_handle =
      device_context->RegisterEnnBuffer(&in_buf);
  const LiteRtTensorBufferHandle out_handle =
      device_context->RegisterEnnBuffer(&out_buf);

  {
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto ctx, CreateContext(enn_manager.get(), device_context.get(),
                                /*num_inputs=*/1, /*num_outputs=*/1));
    LITERT_ASSERT_OK(ctx->AttachInput(0, in_handle));
    LITERT_ASSERT_OK(ctx->AttachOutput(0, out_handle));
    LITERT_ASSERT_OK(ctx->Invoke());
  }

  EXPECT_FALSE(fake.buffers_set_on_close);
  EXPECT_THAT(
      fake.events,
      ElementsAre("OpenModel", "SetBuffer(IN,0)", "SetBuffer(OUT,0)", "Commit",
                  "Execute", "Uncommit", "UnsetBuffers", "CloseModel"));
}

}  // namespace
}  // namespace litert::samsung
