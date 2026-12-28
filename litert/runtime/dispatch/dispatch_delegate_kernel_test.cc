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

#include "litert/runtime/dispatch/dispatch_delegate_kernel.h"

#include <atomic>
#include <cstdint>

#include <gtest/gtest.h>
#include "litert/c/litert_common.h"
#include "litert/c/litert_event_type.h"
#include "litert/core/dispatch_op_schema.h"
#include "litert/runtime/event.h"

#if LITERT_HAS_SYNC_FENCE_SUPPORT && defined(__linux__)
#include <sys/eventfd.h>
#include <unistd.h>
#endif  // LITERT_HAS_SYNC_FENCE_SUPPORT && defined(__linux__)

namespace litert::internal {
namespace {

#if LITERT_HAS_CUSTOM_EVENT_SUPPORT
struct FakeCustomEvent : public LiteRtCustomEventT {
  std::atomic<int> ref_count{1};
  int signaled = 0;
  int wait_calls = 0;

  FakeCustomEvent() {
    Retain = [](LiteRtCustomEvent event) {
      static_cast<FakeCustomEvent*>(event)->ref_count.fetch_add(
          1, std::memory_order_relaxed);
    };
    Release = [](LiteRtCustomEvent event) {
      auto* self = static_cast<FakeCustomEvent*>(event);
      if (self->ref_count.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        delete self;
      }
    };
    Wait = [](LiteRtCustomEvent event, int64_t) {
      ++static_cast<FakeCustomEvent*>(event)->wait_calls;
    };
    IsSignaled = [](LiteRtCustomEvent event) {
      return static_cast<FakeCustomEvent*>(event)->signaled;
    };
    GetNative = nullptr;
  }
};
#endif  // LITERT_HAS_CUSTOM_EVENT_SUPPORT

TEST(DispatchDelegateKernelTest, BuildExecutableBytecodeBufferWithoutFd) {
  const DispatchOpOptions dispatch_options = {
      .bytecode_size = 64,
      .bytecode_offset = 128,
      .name = "main",
  };

  auto bytecode_buffer =
      BuildExecutableBytecodeBuffer(dispatch_options, /*alloc_base=*/nullptr,
                                    /*alloc_base_fd=*/-1,
                                    /*alloc_base_file_offset=*/0,
                                    /*alloc_base_size=*/0,
                                    /*has_alloc_base_file_region=*/false);
  ASSERT_TRUE(bytecode_buffer);
  EXPECT_EQ(bytecode_buffer->fd, -1);
  EXPECT_EQ(bytecode_buffer->offset, dispatch_options.bytecode_offset);
  EXPECT_EQ(bytecode_buffer->size, dispatch_options.bytecode_size);
  EXPECT_EQ(bytecode_buffer->alloc_base_file_offset, 0);
}

TEST(DispatchDelegateKernelTest, BuildExecutableBytecodeBufferWithFd) {
  const DispatchOpOptions dispatch_options = {
      .bytecode_size = 64,
      .bytecode_offset = 128,
      .name = "main",
  };

  auto bytecode_buffer =
      BuildExecutableBytecodeBuffer(dispatch_options, /*alloc_base=*/nullptr,
                                    /*alloc_base_fd=*/17,
                                    /*alloc_base_file_offset=*/4096,
                                    /*alloc_base_size=*/8192,
                                    /*has_alloc_base_file_region=*/true);
  ASSERT_TRUE(bytecode_buffer);
#if defined(_WIN32)
  // Never passed on Windows; the model file goes through
  // LiteRtDispatchDeviceContextSetModelFile.
  EXPECT_EQ(bytecode_buffer->fd, -1);
#else
  EXPECT_EQ(bytecode_buffer->fd, 17);
#endif  // defined(_WIN32)
  EXPECT_EQ(bytecode_buffer->offset, dispatch_options.bytecode_offset);
  EXPECT_EQ(bytecode_buffer->alloc_base_file_offset, 4096u);
  EXPECT_EQ(bytecode_buffer->alloc_base_file_offset + bytecode_buffer->offset,
            4096u + dispatch_options.bytecode_offset);
  EXPECT_EQ(bytecode_buffer->size, dispatch_options.bytecode_size);
}

TEST(DispatchDelegateKernelTest,
     BuildExecutableBytecodeBufferRejectsOutOfBoundsBytecode) {
  const DispatchOpOptions dispatch_options = {
      .bytecode_size = 64,
      .bytecode_offset = 128,
      .name = "main",
  };

  auto bytecode_buffer =
      BuildExecutableBytecodeBuffer(dispatch_options, /*alloc_base=*/nullptr,
                                    /*alloc_base_fd=*/17,
                                    /*alloc_base_file_offset=*/4096,
                                    /*alloc_base_size=*/191,
                                    /*has_alloc_base_file_region=*/true);
  ASSERT_FALSE(bytecode_buffer);
}

TEST(DispatchDelegateKernelTest, BuildExecutableBytecodeBufferRejectsMissingFd) {
  const DispatchOpOptions dispatch_options = {
      .bytecode_size = 64,
      .bytecode_offset = 128,
      .name = "main",
  };

  auto bytecode_buffer =
      BuildExecutableBytecodeBuffer(dispatch_options, /*alloc_base=*/nullptr,
                                    /*alloc_base_fd=*/-1,
                                    /*alloc_base_file_offset=*/4096,
                                    /*alloc_base_size=*/8192,
                                    /*has_alloc_base_file_region=*/true);
  ASSERT_FALSE(bytecode_buffer);
}

#if LITERT_HAS_CUSTOM_EVENT_SUPPORT
TEST(DispatchDelegateKernelTest,
     IsEventReadyForDeferredUnregistrationRespectsCustomEventIsSignaled) {
  auto* custom_event = new FakeCustomEvent();
  LiteRtEventT event;
  event.type = LiteRtEventTypeCustom;
  event.custom_event = custom_event;
  custom_event->Retain(custom_event);

  // Unsignaled custom event must stay deferred without calling Wait().
  custom_event->signaled = 0;
  EXPECT_FALSE(IsEventReadyForDeferredUnregistration(event));
  EXPECT_EQ(custom_event->wait_calls, 0);

  // Signaled custom event becomes ready for unregistration.
  custom_event->signaled = 1;
  EXPECT_TRUE(IsEventReadyForDeferredUnregistration(event));
  EXPECT_EQ(custom_event->wait_calls, 0);

  // If IsSignaled cannot be queried (e.g. null callback), treat as ready to
  // avoid leaking deferred buffer handles.
  custom_event->IsSignaled = nullptr;
  EXPECT_TRUE(IsEventReadyForDeferredUnregistration(event));

  custom_event->Release(custom_event);

  // Null custom_event handle also falls back to ready to avoid leaks.
  LiteRtEventT null_custom_event;
  null_custom_event.type = LiteRtEventTypeCustom;
  null_custom_event.custom_event = nullptr;
  EXPECT_TRUE(IsEventReadyForDeferredUnregistration(null_custom_event));
}
#endif  // LITERT_HAS_CUSTOM_EVENT_SUPPORT

#if LITERT_HAS_SYNC_FENCE_SUPPORT && defined(__linux__)
TEST(DispatchDelegateKernelTest,
     IsEventReadyForDeferredUnregistrationRespectsSyncFenceFd) {
  int efd = eventfd(/*initval=*/0, /*flags=*/0);
  ASSERT_GE(efd, 0);

  LiteRtEventT event;
  event.type = LiteRtEventTypeSyncFenceFd;
  event.fd = efd;
  event.owns_fd = true;

  EXPECT_FALSE(IsEventReadyForDeferredUnregistration(event));

  const uint64_t val = 1;
  ASSERT_EQ(write(efd, &val, sizeof(val)), sizeof(val));
  EXPECT_TRUE(IsEventReadyForDeferredUnregistration(event));

  // Invalid fd falls back to ready to avoid leaking deferred buffer handles.
  LiteRtEventT invalid_fd_event;
  invalid_fd_event.type = LiteRtEventTypeSyncFenceFd;
  invalid_fd_event.fd = -1;
  invalid_fd_event.owns_fd = false;
  EXPECT_TRUE(IsEventReadyForDeferredUnregistration(invalid_fd_event));
}
#endif  // LITERT_HAS_SYNC_FENCE_SUPPORT && defined(__linux__)

}  // namespace
}  // namespace litert::internal
