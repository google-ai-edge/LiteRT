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

#include <atomic>
#include <cstddef>
#include <functional>
#include <memory>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/synchronization/notification.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/profiling_info.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/webgpu/execution_environment.h"  // from @ml_drift
#include "ml_drift/webgpu/spatial_tensor.h"  // from @ml_drift
#include "ml_drift/webgpu/webgpu_headers.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/gpu_backend.h"
#include "ml_drift_delegate/delegate/gpu_backend_webgpu.h"
#include "ml_drift_delegate/delegate/shared_memory_manager/shared_memory_manager_webgpu_common.h"
#include "ml_drift_delegate/delegate/webgpu_oom_check.h"

namespace litert::ml_drift {
namespace {

using ::absl_testing::StatusIs;

// Dawn's Null backend enforces a 512 MiB total device cap (with default
// maxBufferSize of 256 MiB and maxStorageBufferBindingSize of 128 MiB). Four
// 120 MiB buffers consume 480 MiB, leaving 32 MiB free so a fifth 120 MiB
// allocation triggers OutOfMemory.
constexpr size_t kNullBackendBufferBytes = 120ULL * 1024 * 1024;
constexpr int kNullBackendFillCount = 4;

TEST(GpuBackendWebGpuOomTest, CreateIOBufferWithSizeReturnsResourceExhausted) {
  ::ml_drift::webgpu::ExecutionEnvironment env(wgpu::BackendType::Null);
  ASSERT_OK(env.Initialize({}));
  GpuBackendWebGpu backend(&env);

  std::vector<std::unique_ptr<GpuIOBuffer>> buffers;
  for (int i = 0; i < kNullBackendFillCount; ++i) {
    ASSERT_OK_AND_ASSIGN(
        auto buf, backend.CreateIOBufferWithSize(::ml_drift::DataType::kFloat32,
                                                 kNullBackendBufferBytes,
                                                 /*input=*/true));
    buffers.push_back(std::move(buf));
  }

  EXPECT_THAT(
      backend.CreateIOBufferWithSize(::ml_drift::DataType::kFloat32,
                                     kNullBackendBufferBytes, /*input=*/true),
      StatusIs(absl::StatusCode::kResourceExhausted));
}

TEST(GpuBackendWebGpuOomTest,
     CreateOutputIOBufferCleansUpStorageBufferOnMappableOom) {
  ::ml_drift::webgpu::ExecutionEnvironment env(wgpu::BackendType::Null);
  ASSERT_OK(env.Initialize({}));
  GpuBackendWebGpu backend(&env);

  // Fill 360 MiB (3 x 120 MiB), leaving 152 MiB free. An output buffer of
  // 120 MiB needs 240 MiB (storage + mappable), so storage succeeds and the
  // mappable buffer hits OOM. On failure, no buffer should leak so a single
  // 120 MiB input buffer still fits afterwards.
  std::vector<std::unique_ptr<GpuIOBuffer>> buffers;
  for (int i = 0; i < kNullBackendFillCount - 1; ++i) {
    ASSERT_OK_AND_ASSIGN(
        auto buf, backend.CreateIOBufferWithSize(::ml_drift::DataType::kFloat32,
                                                 kNullBackendBufferBytes,
                                                 /*input=*/true));
    buffers.push_back(std::move(buf));
  }

  EXPECT_THAT(
      backend.CreateIOBufferWithSize(::ml_drift::DataType::kFloat32,
                                     kNullBackendBufferBytes, /*input=*/false),
      StatusIs(absl::StatusCode::kResourceExhausted));

  EXPECT_OK(backend.CreateIOBufferWithSize(
      ::ml_drift::DataType::kFloat32, kNullBackendBufferBytes, /*input=*/true));
}

TEST(GpuBackendWebGpuOomTest, UpdateSpatialTensorReturnsResourceExhausted) {
  ::ml_drift::webgpu::ExecutionEnvironment env(wgpu::BackendType::Null);
  ASSERT_OK(env.Initialize({}));
  GpuBackendWebGpu backend(&env);

  std::vector<std::unique_ptr<GpuIOBuffer>> fillers;
  for (int i = 0; i < kNullBackendFillCount; ++i) {
    ASSERT_OK_AND_ASSIGN(
        auto buf, backend.CreateIOBufferWithSize(::ml_drift::DataType::kFloat32,
                                                 kNullBackendBufferBytes,
                                                 /*input=*/true));
    fillers.push_back(std::move(buf));
  }

  ::ml_drift::TensorDescriptor desc(::ml_drift::DataType::kFloat32,
                                    ::ml_drift::TensorStorageType::kBuffer,
                                    ::ml_drift::Layout::kHWC);
  desc.SetBHWCShape(::ml_drift::BHWC(1, 1, 1024, 30 * 1024));

  ::ml_drift::webgpu::SpatialTensor tensor;
  int release_count = 0;
  auto release_cb = std::make_unique<std::function<void()>>(
      [&release_count]() { ++release_count; });
  EXPECT_THAT(backend.UpdateSpatialTensor(&tensor, desc,
                                          /*page_adjusted_offset=*/0,
                                          std::move(release_cb)),
              StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_EQ(release_count, 1);
  EXPECT_FALSE(tensor.IsValidMemory());
}

TEST(GpuBackendWebGpuOomTest, UpdateSpatialTensorInvokesReleaseCallbackOnOk) {
  ::ml_drift::webgpu::ExecutionEnvironment env(wgpu::BackendType::Null);
  ASSERT_OK(env.Initialize({}));
  GpuBackendWebGpu backend(&env);

  ::ml_drift::TensorDescriptor desc(::ml_drift::DataType::kFloat32,
                                    ::ml_drift::TensorStorageType::kBuffer,
                                    ::ml_drift::Layout::kHWC);
  desc.SetBHWCShape(::ml_drift::BHWC(1, 1, 4, 4));

  ::ml_drift::webgpu::SpatialTensor tensor;
  int release_count = 0;
  auto release_cb = std::make_unique<std::function<void()>>(
      [&release_count]() { ++release_count; });
  EXPECT_OK(backend.UpdateSpatialTensor(&tensor, desc,
                                        /*page_adjusted_offset=*/0,
                                        std::move(release_cb)));
  EXPECT_EQ(release_count, 1);
  EXPECT_TRUE(tensor.IsValidMemory());
}

TEST(GpuBackendWebGpuOomTest,
     DispatchWaitsForAllAsyncUploadsAndReturnsStickyError) {
  ::ml_drift::webgpu::ExecutionEnvironment env(wgpu::BackendType::Null);
  ASSERT_OK(env.Initialize({}));
  GpuBackendWebGpu backend(&env);

  // Use multiple pre-notified failed uploads and multiple delayed slow uploads
  // so that regardless of flat_hash_map iteration order, Dispatch() encounters
  // a failed upload while slow uploads are still running and must still wait
  // for every upload before returning.
  constexpr int kUploadCountPerGroup = 8;
  auto failed_notif = std::make_shared<absl::Notification>();
  auto failed_status =
      std::make_shared<absl::Status>(absl::ResourceExhaustedError("oom"));
  failed_notif->Notify();

  auto slow_notif = std::make_shared<absl::Notification>();
  auto slow_status = std::make_shared<absl::Status>(absl::OkStatus());

  std::vector<::ml_drift::webgpu::NotifiedTensor> failed_tensors(
      kUploadCountPerGroup);
  std::vector<::ml_drift::webgpu::NotifiedTensor> slow_tensors(
      kUploadCountPerGroup);
  ::ml_drift::CreateGpuModelInfo create_info;
  for (int i = 0; i < kUploadCountPerGroup; ++i) {
    failed_tensors[i].set_upload_notification(failed_notif);
    failed_tensors[i].set_upload_status(failed_status);
    create_info.external_immutable_tensors[i] = &failed_tensors[i];

    slow_tensors[i].set_upload_notification(slow_notif);
    slow_tensors[i].set_upload_status(slow_status);
    create_info.external_immutable_tensors[kUploadCountPerGroup + i] =
        &slow_tensors[i];
  }

  GpuInferenceContextWebGpu ctx(&backend, /*memory_manager=*/nullptr,
                                create_info,
                                /*num_steps_of_command_buffer_preparations=*/1);

  std::atomic<bool> slow_done{false};
  std::thread uploader([&] {
    absl::SleepFor(absl::Milliseconds(30));
    slow_done.store(true, std::memory_order_release);
    slow_notif->Notify();
  });

  EXPECT_THAT(ctx.Dispatch(), StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_TRUE(slow_done.load(std::memory_order_acquire));
  uploader.join();

  // Subsequent dispatches and Profile() must continue returning the sticky
  // upload error.
  EXPECT_THAT(ctx.Dispatch(), StatusIs(absl::StatusCode::kResourceExhausted));
  ::ml_drift::ProfilingInfo profiling_info;
  EXPECT_THAT(ctx.Profile(profiling_info),
              StatusIs(absl::StatusCode::kResourceExhausted));
}

TEST(GpuBackendWebGpuOomTest,
     DispatchSucceedsWithOkUploadsAndNullUploadStatus) {
  ::ml_drift::webgpu::ExecutionEnvironment env(wgpu::BackendType::Null);
  ASSERT_OK(env.Initialize({}));
  GpuBackendWebGpu backend(&env);

  auto ok_notif = std::make_shared<absl::Notification>();
  auto ok_status = std::make_shared<absl::Status>(absl::OkStatus());
  ok_notif->Notify();

  auto null_status_notif = std::make_shared<absl::Notification>();
  null_status_notif->Notify();

  ::ml_drift::webgpu::NotifiedTensor ok_tensor;
  ok_tensor.set_upload_notification(ok_notif);
  ok_tensor.set_upload_status(ok_status);

  ::ml_drift::webgpu::NotifiedTensor null_status_tensor;
  null_status_tensor.set_upload_notification(null_status_notif);

  ::ml_drift::CreateGpuModelInfo create_info;
  create_info.external_immutable_tensors[0] = &ok_tensor;
  create_info.external_immutable_tensors[1] = &null_status_tensor;

  GpuInferenceContextWebGpu ctx(&backend, /*memory_manager=*/nullptr,
                                create_info,
                                /*num_steps_of_command_buffer_preparations=*/0);
  EXPECT_OK(ctx.Dispatch());
}

TEST(GpuBackendWebGpuOomTest, ProfileWaitsForAsyncUploadsAndPropagatesError) {
  ::ml_drift::webgpu::ExecutionEnvironment env(wgpu::BackendType::Null);
  ASSERT_OK(env.Initialize({}));
  GpuBackendWebGpu backend(&env);

  auto notif = std::make_shared<absl::Notification>();
  auto status =
      std::make_shared<absl::Status>(absl::ResourceExhaustedError("oom"));
  ::ml_drift::webgpu::NotifiedTensor tensor;
  tensor.set_upload_notification(notif);
  tensor.set_upload_status(status);

  ::ml_drift::CreateGpuModelInfo create_info;
  create_info.external_immutable_tensors[0] = &tensor;

  GpuInferenceContextWebGpu ctx(&backend, /*memory_manager=*/nullptr,
                                create_info,
                                /*num_steps_of_command_buffer_preparations=*/0);
  std::atomic<bool> finished{false};
  std::thread uploader([&] {
    absl::SleepFor(absl::Milliseconds(20));
    finished.store(true, std::memory_order_release);
    notif->Notify();
  });

  ::ml_drift::ProfilingInfo profiling_info;
  EXPECT_THAT(ctx.Profile(profiling_info),
              StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_TRUE(finished.load(std::memory_order_acquire));
  uploader.join();
}

TEST(GpuBackendWebGpuOomTest, DestructorWaitsForInFlightAsyncUploads) {
  ::ml_drift::webgpu::ExecutionEnvironment env(wgpu::BackendType::Null);
  ASSERT_OK(env.Initialize({}));
  GpuBackendWebGpu backend(&env);

  auto notif = std::make_shared<absl::Notification>();
  auto status = std::make_shared<absl::Status>(absl::OkStatus());
  ::ml_drift::webgpu::NotifiedTensor tensor;
  tensor.set_upload_notification(notif);
  tensor.set_upload_status(status);

  ::ml_drift::CreateGpuModelInfo create_info;
  create_info.external_immutable_tensors[0] = &tensor;

  std::atomic<bool> finished{false};
  std::thread uploader([&] {
    absl::SleepFor(absl::Milliseconds(20));
    finished.store(true, std::memory_order_release);
    notif->Notify();
  });

  {
    GpuInferenceContextWebGpu ctx(
        &backend, /*memory_manager=*/nullptr, create_info,
        /*num_steps_of_command_buffer_preparations=*/0);
  }
  EXPECT_TRUE(finished.load(std::memory_order_acquire));
  uploader.join();
}

TEST(ScopedWebGpuOomCheckTest, CapturesValidationErrorAndBalancesOnEarlyExit) {
  ::ml_drift::webgpu::ExecutionEnvironment env(wgpu::BackendType::Null);
  ASSERT_OK(env.Initialize({}));

  // Skipping Check() must pop both scopes in the destructor so subsequent
  // checks stay balanced.
  {
    ScopedWebGpuOomCheck unchecked(env.device());
    wgpu::BufferDescriptor ok_desc = {
        .usage = wgpu::BufferUsage::Storage,
        .size = 64,
    };
    wgpu::Buffer ok_buf = env.device().CreateBuffer(&ok_desc);
    EXPECT_TRUE(ok_buf);
  }

  // Trigger a WebGPU validation error (size exceeding maxBufferSize).
  {
    ScopedWebGpuOomCheck oom_check(env.device());
    wgpu::BufferDescriptor bad_desc = {
        .usage = wgpu::BufferUsage::Storage,
        .size = 1024ULL * 1024 * 1024,
    };
    wgpu::Buffer bad_buf = env.device().CreateBuffer(&bad_desc);
    (void)bad_buf;
    EXPECT_THAT(oom_check.Check("ScopedWebGpuOomCheckTest"),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // A subsequent valid allocation should report OkStatus.
  {
    ScopedWebGpuOomCheck oom_check(env.device());
    wgpu::BufferDescriptor ok_desc = {
        .usage = wgpu::BufferUsage::Storage,
        .size = 64,
    };
    wgpu::Buffer ok_buf = env.device().CreateBuffer(&ok_desc);
    EXPECT_OK(oom_check.Check("ScopedWebGpuOomCheckTest"));
    EXPECT_TRUE(ok_buf);
  }
}

TEST(ScopedWebGpuOomCheckTest, DetectsLostDeviceAfterDestroy) {
  ::ml_drift::webgpu::ExecutionEnvironment env(wgpu::BackendType::Null);
  ASSERT_OK(env.Initialize({}));
  GpuBackendWebGpu backend(&env);

  EXPECT_FALSE(IsWebGpuDeviceLost(env.device()));
  env.device().Destroy();
  EXPECT_TRUE(IsWebGpuDeviceLost(env.device()));

  wgpu::BufferDescriptor desc = {
      .usage = wgpu::BufferUsage::Storage,
      .size = 64,
  };
  EXPECT_THAT(
      LITERT_WEBGPU_CHECK_OOM(env.device(), env.device().CreateBuffer(&desc)),
      StatusIs(absl::StatusCode::kUnavailable));
  EXPECT_THAT(backend.CreateIOBufferWithSize(::ml_drift::DataType::kFloat32, 64,
                                             /*input=*/true),
              StatusIs(absl::StatusCode::kUnavailable));
}

TEST(ScopedWebGpuOomCheckTest, InvokesOnErrorCallbackOnlyOnFailure) {
  ::ml_drift::webgpu::ExecutionEnvironment env(wgpu::BackendType::Null);
  ASSERT_OK(env.Initialize({}));

  int error_count = 0;
  wgpu::BufferDescriptor ok_desc = {
      .usage = wgpu::BufferUsage::Storage,
      .size = 64,
  };
  EXPECT_OK(LITERT_WEBGPU_CHECK_OOM(env.device(),
                                    env.device().CreateBuffer(&ok_desc),
                                    [&] { ++error_count; }));
  EXPECT_EQ(error_count, 0);

  // Validation error on handle-returning expression triggers () lambda.
  wgpu::BufferDescriptor bad_desc = {
      .usage = wgpu::BufferUsage::Storage,
      .size = 1024ULL * 1024 * 1024,
  };
  EXPECT_THAT(LITERT_WEBGPU_CHECK_OOM(env.device(),
                                      env.device().CreateBuffer(&bad_desc),
                                      [&] { ++error_count; }),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(error_count, 1);

  // absl::AnyInvocable taking const absl::Status& receives the error status.
  absl::Status observed_status;
  absl::AnyInvocable<void(const absl::Status&) &&> on_error =
      [&](const absl::Status& s) { observed_status = s; };
  EXPECT_THAT(LITERT_WEBGPU_CHECK_OOM(
                  env.device(), absl::ResourceExhaustedError("injected"),
                  std::move(on_error)),
              StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_THAT(observed_status, StatusIs(absl::StatusCode::kResourceExhausted));

  // Empty AnyInvocable and nullptr are safe no-ops on error.
  absl::AnyInvocable<void()> empty_cb;
  EXPECT_THAT(LITERT_WEBGPU_CHECK_OOM(env.device(), absl::InternalError("fail"),
                                      std::move(empty_cb)),
              StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(LITERT_WEBGPU_CHECK_OOM(env.device(), absl::InternalError("fail"),
                                      nullptr),
              StatusIs(absl::StatusCode::kInternal));
}

}  // namespace
}  // namespace litert::ml_drift
