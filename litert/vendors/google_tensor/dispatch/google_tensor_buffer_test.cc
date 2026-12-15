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

#include "litert/vendors/google_tensor/dispatch/google_tensor_buffer.h"

#if defined(__linux__)
#include <fcntl.h>
#include <sys/eventfd.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif  // defined(__linux__)

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "litert/c/internal/litert_custom_tensor_buffer_handlers_def.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_layout.h"
#include "litert/test/matchers.h"
#include "litert/vendors/c/litert_dispatch_api.h"

namespace litert::google_tensor {
namespace {

using ::testing::litert::IsError;

constexpr int32_t kDims[] = {16};
constexpr LiteRtRankedTensorType kFloatType = {
    kLiteRtElementTypeFloat32,
    BuildLayout(kDims),
};

LiteRtStatus CreateBuf(size_t bytes, HwMemoryInfoPtr* out,
                       const LiteRtRankedTensorType& type = kFloatType,
                       size_t packed_bytes = 0) {
  return kGoogleTensorCustomBufferHandlersDef.create_func(
      nullptr, nullptr, &type, kLiteRtTensorBufferTypeGoogleTensorBuffer, bytes,
      packed_bytes > 0 ? packed_bytes : bytes, out);
}

LiteRtStatus ImportBuf(HwMemoryHandle handle, size_t bytes,
                       HwMemoryInfoPtr* out,
                       const LiteRtRankedTensorType& type = kFloatType) {
  return kGoogleTensorCustomBufferHandlersDef.import_func(
      nullptr, nullptr, &type, kLiteRtTensorBufferTypeGoogleTensorBuffer,
      handle, bytes, bytes, out);
}

LiteRtStatus LockBuf(HwMemoryInfoPtr info, LiteRtTensorBufferLockMode mode,
                     void** ptr) {
  return kGoogleTensorCustomBufferHandlersDef.lock_func(info, mode, ptr);
}

LiteRtStatus UnlockBuf(HwMemoryInfoPtr info) {
  return kGoogleTensorCustomBufferHandlersDef.unlock_func(info);
}

LiteRtStatus ClearBuf(HwMemoryInfoPtr info) {
  return kGoogleTensorCustomBufferHandlersDef.clear_func(info);
}

struct ScopedBuffer {
  ScopedBuffer() = default;
  ScopedBuffer(const ScopedBuffer&) = delete;
  ScopedBuffer& operator=(const ScopedBuffer&) = delete;
  ~ScopedBuffer() { Reset(); }

  LiteRtStatus Reset() {
    if (info == nullptr) {
      return kLiteRtStatusOk;
    }
    HwMemoryInfoPtr ptr = info;
    info = nullptr;
    return kGoogleTensorCustomBufferHandlersDef.destroy_func(ptr);
  }

  HwMemoryInfoPtr info = nullptr;
};

TEST(GoogleTensorBufferTest, QueryInterfaceExposesHandlersDef) {
  LiteRtInterface iface = nullptr;
  LITERT_ASSERT_OK(
      LiteRtDispatchQueryInterface(kLiteRtInterfaceCustomTensorBufferHandlers,
                                   LiteRtApiVersion{1, 0, 0}, &iface));
  ASSERT_NE(iface, nullptr);
  const auto* def =
      static_cast<const LiteRtCustomTensorBufferHandlersDef_V1*>(iface);
  EXPECT_EQ(def->num_supported_buffer_types, 1);
  EXPECT_EQ(def->supported_buffer_types[0],
            kLiteRtTensorBufferTypeGoogleTensorBuffer);
  EXPECT_EQ(static_cast<int>(kLiteRtTensorBufferTypeGoogleTensorBuffer), 103);
}

TEST(GoogleTensorBufferTest, RejectsInvalidArguments) {
  constexpr int32_t kStridedDims[] = {4, 4};
  constexpr uint32_t kStrides[] = {8, 1};
  const LiteRtRankedTensorType strided_type = {
      kLiteRtElementTypeFloat32,
      BuildLayout(kStridedDims, kStrides),
  };

  LiteRtGoogleTensorBufferHandle fd_zero = {.fd = 0};
  LiteRtGoogleTensorBufferHandle invalid_fd = {.fd = -1};
  EXPECT_EQ(GetGoogleTensorBufferFd(&fd_zero), 0);
  EXPECT_EQ(GetGoogleTensorBufferFd(&invalid_fd), -1);
  EXPECT_EQ(GetGoogleTensorBufferFd(nullptr), -1);
  EXPECT_EQ(LookupGoogleTensorBufferState(nullptr), nullptr);
  EXPECT_EQ(LookupGoogleTensorBufferState(&fd_zero), nullptr);
  EXPECT_FALSE(IsGoogleTensorBufferCoherent(nullptr));
  EXPECT_FALSE(IsGoogleTensorBufferCoherent(&fd_zero));
  EXPECT_THAT(
      GoogleTensorExecutionGuard::Acquire(nullptr, /*is_coherent=*/true),
      IsError(kLiteRtStatusErrorInvalidArgument));

  HwMemoryInfoPtr info = nullptr;
  EXPECT_THAT(CreateBuf(64, &info, strided_type),
              IsError(kLiteRtStatusErrorUnsupported));
  EXPECT_THAT(CreateBuf(32, &info, kFloatType, /*packed_bytes=*/64),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ImportBuf(nullptr, 64, &info, strided_type),
              IsError(kLiteRtStatusErrorUnsupported));
  EXPECT_THAT(ImportBuf(nullptr, 64, &info),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ImportBuf(&invalid_fd, 64, &info),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_EQ(info, nullptr);
}

#if defined(__linux__)
TEST(GoogleTensorBufferTest, PosixImportDupFdPermissionsAndExecutionConflict) {
  const std::string path =
      absl::StrCat(::testing::TempDir(), "/gt_buffer_test.bin");
  int fd = open(path.c_str(),
                O_RDWR | O_CREAT | O_TRUNC,  // NOLINT(misc-include-cleaner)
                0600);
  ASSERT_GE(fd, 0);
  absl::Cleanup cleanup = [&fd, &path] {
    if (fd >= 0) {
      close(fd);
    }
    unlink(path.c_str());
  };
  ASSERT_EQ(ftruncate(fd, 128), 0);
  ASSERT_EQ(lseek(fd, 17, SEEK_SET), 17);

  // Oversized import and O_WRONLY fd are rejected.
  LiteRtGoogleTensorBufferHandle handle = {.fd = fd};
  HwMemoryInfoPtr rejected = nullptr;
  EXPECT_THAT(ImportBuf(&handle, 256, &rejected),
              IsError(kLiteRtStatusErrorInvalidArgument));
  const int wo_fd =
      open(path.c_str(), O_WRONLY);  // NOLINT(misc-include-cleaner)
  ASSERT_GE(wo_fd, 0);
  {
    absl::Cleanup close_wo = [wo_fd] { close(wo_fd); };
    LiteRtGoogleTensorBufferHandle wo_handle = {.fd = wo_fd};
    EXPECT_THAT(ImportBuf(&wo_handle, 64, &rejected),
                IsError(kLiteRtStatusErrorInvalidArgument));
  }
  EXPECT_EQ(rejected, nullptr);

  // Import duplicates the fd (preserving seek offset) so closing the caller's
  // fd does not invalidate the imported buffer.
  ScopedBuffer buf;
  LITERT_ASSERT_OK(ImportBuf(&handle, 64, &buf.info));
  EXPECT_EQ(lseek(fd, 0, SEEK_CUR), 17);
  const int dup_fd = GetGoogleTensorBufferFd(buf.info->memory_handle);
  EXPECT_GE(dup_fd, 0);
  EXPECT_NE(dup_fd, fd);
  struct stat orig_st{};
  struct stat dup_st{};
  ASSERT_EQ(fstat(fd, &orig_st), 0);
  ASSERT_EQ(fstat(dup_fd, &dup_st), 0);
  EXPECT_EQ(dup_st.st_dev, orig_st.st_dev);
  EXPECT_EQ(dup_st.st_ino, orig_st.st_ino);
  close(fd);
  fd = -1;

  std::shared_ptr<GoogleTensorBufferCoherencyState> state =
      LookupGoogleTensorBufferState(buf.info->memory_handle);
  ASSERT_NE(state, nullptr);
  EXPECT_FALSE(IsGoogleTensorBufferCoherent(buf.info->memory_handle));

  // Concurrent homogeneous executions succeed; mixed-coherency is rejected.
  LITERT_ASSERT_OK_AND_ASSIGN(
      GoogleTensorExecutionGuard nc1,
      GoogleTensorExecutionGuard::Acquire(state, /*is_coherent=*/false));
  LITERT_ASSERT_OK_AND_ASSIGN(
      GoogleTensorExecutionGuard nc2,
      GoogleTensorExecutionGuard::Acquire(state, /*is_coherent=*/false));
  EXPECT_TRUE(nc1.IsActive());
  EXPECT_THAT(GoogleTensorExecutionGuard::Acquire(state, /*is_coherent=*/true),
              IsError(kLiteRtStatusErrorInvalidArgument));
  nc1.Reset();
  nc2.Reset();
  EXPECT_FALSE(nc1.IsActive());
  EXPECT_THAT(UnlockBuf(buf.info), IsError(kLiteRtStatusErrorRuntimeFailure));
  HwMemoryHandle destroyed_handle = buf.info->memory_handle;
  LITERT_ASSERT_OK(buf.Reset());
  EXPECT_EQ(LookupGoogleTensorBufferState(destroyed_handle), nullptr);
  EXPECT_FALSE(IsGoogleTensorBufferCoherent(destroyed_handle));

  // O_RDONLY fd rejects CPU write / clear.
  const int ro_fd =
      open(path.c_str(), O_RDONLY);  // NOLINT(misc-include-cleaner)
  ASSERT_GE(ro_fd, 0);
  absl::Cleanup close_ro = [ro_fd] { close(ro_fd); };
  LiteRtGoogleTensorBufferHandle ro_handle = {.fd = ro_fd};
  ScopedBuffer ro_view;
  LITERT_ASSERT_OK(ImportBuf(&ro_handle, 64, &ro_view.info));
  void* ptr = nullptr;
  EXPECT_THAT(LockBuf(ro_view.info, kLiteRtTensorBufferLockModeWrite, &ptr),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(LockBuf(ro_view.info, kLiteRtTensorBufferLockModeReadWrite, &ptr),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ClearBuf(ro_view.info),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(GoogleTensorBufferTest, DeferredExecutionReleaseWaitsForCompletionFence) {
  GoogleTensorCompletionFence empty_fence({});
  EXPECT_TRUE(empty_fence.IsSignaled());

  const std::string path =
      absl::StrCat(::testing::TempDir(), "/gt_deferred_fence_test.bin");
  int file_fd =
      open(path.c_str(),
           O_RDWR | O_CREAT | O_TRUNC,  // NOLINT(misc-include-cleaner)
           0600);
  ASSERT_GE(file_fd, 0);
  int efd1 = eventfd(0, 0);
  int efd2 = eventfd(0, 0);
  ASSERT_GE(efd1, 0);
  ASSERT_GE(efd2, 0);
  absl::Cleanup cleanup = [&] {
    close(file_fd);
    close(efd1);
    close(efd2);
    unlink(path.c_str());
  };
  ASSERT_EQ(ftruncate(file_fd, 64), 0);

  LiteRtGoogleTensorBufferHandle handle = {.fd = file_fd};
  ScopedBuffer buf;
  LITERT_ASSERT_OK(ImportBuf(&handle, 64, &buf.info));
  std::shared_ptr<GoogleTensorBufferCoherencyState> state =
      LookupGoogleTensorBufferState(buf.info->memory_handle);
  ASSERT_NE(state, nullptr);

  const int dup_efd1 = dup(efd1);
  const int dup_efd2 = dup(efd2);
  ASSERT_GE(dup_efd1, 0);
  ASSERT_GE(dup_efd2, 0);
  auto fence = std::make_shared<GoogleTensorCompletionFence>(
      std::vector<int>{dup_efd1, dup_efd2});
  EXPECT_FALSE(fence->IsSignaled());

  {
    LITERT_ASSERT_OK_AND_ASSIGN(
        GoogleTensorExecutionGuard guard,
        GoogleTensorExecutionGuard::Acquire(state, /*is_coherent=*/false));
    guard.DeferReleaseUntilSignaled(fence);
    EXPECT_FALSE(guard.IsActive());
  }

  // While either fence fd is unsignaled, opposite-coherency execution is
  // rejected while homogeneous execution succeeds.
  EXPECT_THAT(GoogleTensorExecutionGuard::Acquire(state, /*is_coherent=*/true),
              IsError(kLiteRtStatusErrorInvalidArgument));
  LITERT_ASSERT_OK(
      GoogleTensorExecutionGuard::Acquire(state, /*is_coherent=*/false));

  const uint64_t signal_val = 1;
  ASSERT_EQ(write(efd1, &signal_val, sizeof(signal_val)),
            static_cast<ssize_t>(sizeof(signal_val)));
  EXPECT_FALSE(fence->IsSignaled());
  EXPECT_THAT(GoogleTensorExecutionGuard::Acquire(state, /*is_coherent=*/true),
              IsError(kLiteRtStatusErrorInvalidArgument));

  // Once all fence fds signal, `Acquire` reaps the completed async execution
  // and clears the opposite-coherency conflict.
  ASSERT_EQ(write(efd2, &signal_val, sizeof(signal_val)),
            static_cast<ssize_t>(sizeof(signal_val)));
  Expected<GoogleTensorExecutionGuard> coherent_attempt =
      GoogleTensorExecutionGuard::Acquire(state, /*is_coherent=*/true);
  if (!coherent_attempt) {
    // Non-DMA-BUF POSIX fds fail `DMA_BUF_IOCTL_SYNC`, not the conflict check.
    EXPECT_NE(coherent_attempt.Error().Status(),
              kLiteRtStatusErrorInvalidArgument);
  }
  EXPECT_TRUE(fence->IsSignaled());
}
#endif  // defined(__linux__)

TEST(GoogleTensorBufferTest, ManagedDmaBufCoherencyAndTransitions) {
  if (!IsGoogleTensorBufferSupported()) {
    HwMemoryInfoPtr info = nullptr;
    EXPECT_THAT(CreateBuf(64, &info), IsError(kLiteRtStatusErrorUnsupported));
    GTEST_SKIP() << "DMA-BUF system heap is not available on this platform";
  }

  ScopedBuffer buf;
  LITERT_ASSERT_OK(CreateBuf(64, &buf.info));
  std::shared_ptr<GoogleTensorBufferCoherencyState> state =
      LookupGoogleTensorBufferState(buf.info->memory_handle);
  ASSERT_NE(state, nullptr);
  EXPECT_GE(GetGoogleTensorBufferFd(buf.info->memory_handle), 0);
  EXPECT_FALSE(IsGoogleTensorBufferCoherent(buf.info->memory_handle));

  // Non-coherent Lock / Unlock / Clear.
  void* ptr = nullptr;
  LITERT_ASSERT_OK(LockBuf(buf.info, kLiteRtTensorBufferLockModeWrite, &ptr));
  static_cast<uint32_t*>(ptr)[0] = 42u;
  LITERT_ASSERT_OK(UnlockBuf(buf.info));
  LITERT_ASSERT_OK(ClearBuf(buf.info));

  // Coherent execution allows concurrent coherent guards, rejects non-coherent.
  {
    LITERT_ASSERT_OK_AND_ASSIGN(
        GoogleTensorExecutionGuard g1,
        GoogleTensorExecutionGuard::Acquire(state, /*is_coherent=*/true));
    LITERT_ASSERT_OK_AND_ASSIGN(
        GoogleTensorExecutionGuard g2,
        GoogleTensorExecutionGuard::Acquire(state, /*is_coherent=*/true));
    EXPECT_THAT(
        GoogleTensorExecutionGuard::Acquire(state, /*is_coherent=*/false),
        IsError(kLiteRtStatusErrorInvalidArgument));
  }
  EXPECT_TRUE(IsGoogleTensorBufferCoherent(buf.info->memory_handle));

  // Coherent CPU write rejects nested Lock/Clear and flushes on transition back
  // to non-coherent (preserving the written value).
  LITERT_ASSERT_OK(LockBuf(buf.info, kLiteRtTensorBufferLockModeWrite, &ptr));
  void* nested = nullptr;
  EXPECT_THAT(LockBuf(buf.info, kLiteRtTensorBufferLockModeRead, &nested),
              IsError(kLiteRtStatusErrorRuntimeFailure));
  EXPECT_THAT(ClearBuf(buf.info), IsError(kLiteRtStatusErrorRuntimeFailure));
  static_cast<uint32_t*>(ptr)[0] = 0x12345678u;
  LITERT_ASSERT_OK(UnlockBuf(buf.info));
  EXPECT_THAT(UnlockBuf(buf.info), IsError(kLiteRtStatusErrorRuntimeFailure));

  LITERT_ASSERT_OK(
      GoogleTensorExecutionGuard::Acquire(state, /*is_coherent=*/false));
  EXPECT_FALSE(IsGoogleTensorBufferCoherent(buf.info->memory_handle));

  LITERT_ASSERT_OK(LockBuf(buf.info, kLiteRtTensorBufferLockModeRead, &ptr));
  EXPECT_EQ(static_cast<const uint32_t*>(ptr)[0], 0x12345678u);
  LITERT_ASSERT_OK(UnlockBuf(buf.info));

  // Execution is rejected while CPU-locked in both coherent and non-coherent
  // states; after Unlock, transitioning coherent -> non-coherent flushes dirty
  // writes and transitioning back to coherent restores coherent mode.
  LITERT_ASSERT_OK(
      GoogleTensorExecutionGuard::Acquire(state, /*is_coherent=*/true));
  LITERT_ASSERT_OK(LockBuf(buf.info, kLiteRtTensorBufferLockModeWrite, &ptr));
  static_cast<uint32_t*>(ptr)[0] = 0xCAFEBABEu;
  EXPECT_THAT(GoogleTensorExecutionGuard::Acquire(state, /*is_coherent=*/false),
              IsError(kLiteRtStatusErrorRuntimeFailure));
  EXPECT_THAT(GoogleTensorExecutionGuard::Acquire(state, /*is_coherent=*/true),
              IsError(kLiteRtStatusErrorRuntimeFailure));
  LITERT_ASSERT_OK(UnlockBuf(buf.info));
  LITERT_ASSERT_OK(
      GoogleTensorExecutionGuard::Acquire(state, /*is_coherent=*/false));
  EXPECT_FALSE(IsGoogleTensorBufferCoherent(buf.info->memory_handle));

  LITERT_ASSERT_OK(LockBuf(buf.info, kLiteRtTensorBufferLockModeRead, &ptr));
  EXPECT_THAT(GoogleTensorExecutionGuard::Acquire(state, /*is_coherent=*/true),
              IsError(kLiteRtStatusErrorRuntimeFailure));
  LITERT_ASSERT_OK(UnlockBuf(buf.info));
  LITERT_ASSERT_OK(
      GoogleTensorExecutionGuard::Acquire(state, /*is_coherent=*/true));
  EXPECT_TRUE(IsGoogleTensorBufferCoherent(buf.info->memory_handle));

  ScopedBuffer imported;
  LITERT_ASSERT_OK(ImportBuf(buf.info->memory_handle, 64, &imported.info));
  LITERT_ASSERT_OK(
      LockBuf(imported.info, kLiteRtTensorBufferLockModeRead, &ptr));
  EXPECT_EQ(static_cast<const uint32_t*>(ptr)[0], 0xCAFEBABEu);
  LITERT_ASSERT_OK(UnlockBuf(imported.info));
}

TEST(GoogleTensorBufferTest, ConcurrentLockAndExecutionTransitions) {
  if (!IsGoogleTensorBufferSupported()) {
    GTEST_SKIP() << "DMA-BUF system heap is not available on this platform";
  }

  ScopedBuffer buf;
  LITERT_ASSERT_OK(CreateBuf(64, &buf.info));
  std::shared_ptr<GoogleTensorBufferCoherencyState> state =
      LookupGoogleTensorBufferState(buf.info->memory_handle);
  ASSERT_NE(state, nullptr);

  std::atomic<bool> stop{false};
  std::thread lock_thread([&] {
    for (int i = 0; i < 200; ++i) {
      void* ptr = nullptr;
      if (LockBuf(buf.info, kLiteRtTensorBufferLockModeWrite, &ptr) ==
          kLiteRtStatusOk) {
        static_cast<uint32_t*>(ptr)[0] = static_cast<uint32_t>(i);
        LITERT_EXPECT_OK(UnlockBuf(buf.info));
      }
    }
    stop.store(true, std::memory_order_release);
  });

  std::thread exec_thread([&] {
    for (bool coherent = true; !stop.load(std::memory_order_acquire);
         coherent = !coherent) {
      Expected<GoogleTensorExecutionGuard> guard =
          GoogleTensorExecutionGuard::Acquire(state, coherent);
      if (!guard) {
        EXPECT_EQ(guard.Error().Status(), kLiteRtStatusErrorRuntimeFailure);
      }
    }
  });

  lock_thread.join();
  exec_thread.join();
}

}  // namespace
}  // namespace litert::google_tensor
