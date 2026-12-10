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

#include <objc/runtime.h>

#include <cstdlib>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "litert/vendors/apple_coreai/dispatch/coreai_runtime_wrapper.h"

namespace {

using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;

class ScopedErrorMsg {
 public:
  ScopedErrorMsg() = default;
  ScopedErrorMsg(const ScopedErrorMsg&) = delete;
  ScopedErrorMsg& operator=(const ScopedErrorMsg&) = delete;
  ~ScopedErrorMsg() { std::free(const_cast<char*>(ptr_)); }

  const char** out() {
    std::free(const_cast<char*>(ptr_));
    ptr_ = nullptr;
    return &ptr_;
  }
  const char* get() const { return ptr_; }

 private:
  const char* ptr_ = nullptr;
};

// Regression test verifying that Objective-C runtime class enumeration
// (`objc_copyClassList`, invoked by XCTest at test suite startup) can realize
// every class linked from `:dispatch_api_AppleCoreAI` without crashing on OS
// versions older than macOS 27 / iOS 27 where `CoreAI.framework` is absent
// (weak-linked to NULL).
TEST(CoreAiRuntimeWrapperDarwinTest, ObjCCopyClassListRealizesAllClasses) {
  unsigned int class_count = 0;
  Class* classes = objc_copyClassList(&class_count);
  absl::Cleanup free_classes = [classes] { std::free(classes); };

  EXPECT_NE(classes, nullptr);
  EXPECT_GT(class_count, 0u);
}

TEST(CoreAiRuntimeWrapperDarwinTest, ModelLoadHandlesUnavailableOrMissingPath) {
  ScopedErrorMsg error_msg;
  EXPECT_EQ(CoreAiModelLoad("/nonexistent/bundle.aimodel", /*compute_unit=*/0,
                            /*keep_model_cache=*/0, error_msg.out()),
            nullptr);
  ASSERT_NE(error_msg.get(), nullptr);
  if (__builtin_available(macOS 27.0, iOS 27.0, *)) {
    EXPECT_THAT(error_msg.get(), Not(IsEmpty()));
  } else {
    EXPECT_THAT(error_msg.get(), HasSubstr("requires macOS 27.0"));
  }

  EXPECT_EQ(CoreAiModelLoad("/nonexistent/bundle.aimodel", /*compute_unit=*/0,
                            /*keep_model_cache=*/0, /*error_msg=*/nullptr),
            nullptr);
}

TEST(CoreAiRuntimeWrapperDarwinTest, BufferCreateChecksAvailability) {
  const int dim = 1;
  float value = 0.0f;
  ScopedErrorMsg error_msg;
  CoreAiBufferHandle buffer =
      CoreAiBufferCreate(&dim, /*rank=*/1, /*dtype=*/"float32", &value,
                         sizeof(value), error_msg.out());
  absl::Cleanup destroy_buffer = [buffer] { CoreAiBufferDestroy(buffer); };

  if (__builtin_available(macOS 27.0, iOS 27.0, *)) {
    EXPECT_NE(buffer, nullptr);
    EXPECT_EQ(error_msg.get(), nullptr);
  } else {
    EXPECT_EQ(buffer, nullptr);
    ASSERT_NE(error_msg.get(), nullptr);
    EXPECT_THAT(error_msg.get(), HasSubstr("requires macOS 27.0"));
  }
}

TEST(CoreAiRuntimeWrapperDarwinTest, OwnedBufferCreateChecksAvailability) {
  const int dim = 1;
  ScopedErrorMsg error_msg;
  CoreAiBufferHandle buffer = CoreAiOwnedBufferCreate(
      &dim, /*rank=*/1, /*dtype=*/"float32", /*capacity=*/64, error_msg.out());
  absl::Cleanup destroy_buffer = [buffer] { CoreAiBufferDestroy(buffer); };

  if (__builtin_available(macOS 27.0, iOS 27.0, *)) {
    EXPECT_NE(buffer, nullptr);
    EXPECT_EQ(error_msg.get(), nullptr);
  } else {
    EXPECT_EQ(buffer, nullptr);
    ASSERT_NE(error_msg.get(), nullptr);
    EXPECT_THAT(error_msg.get(), HasSubstr("requires macOS 27.0"));
  }
}

TEST(CoreAiRuntimeWrapperDarwinTest,
     OwnedBufferViewChecksAvailabilityAndHandleType) {
  const int dim = 1;
  ScopedErrorMsg error_msg;
  CoreAiBufferHandle foreign_handle =
      reinterpret_cast<CoreAiBufferHandle>(objc_getClass("NSObject"));
  CoreAiBufferHandle view = CoreAiOwnedBufferView(
      foreign_handle, &dim, /*rank=*/1, /*dtype=*/"float32", /*byte_offset=*/0,
      /*capacity=*/4, error_msg.out());
  absl::Cleanup destroy_view = [view] { CoreAiBufferDestroy(view); };

  EXPECT_EQ(view, nullptr);
  ASSERT_NE(error_msg.get(), nullptr);
  if (__builtin_available(macOS 27.0, iOS 27.0, *)) {
    EXPECT_THAT(error_msg.get(), HasSubstr("Invalid CoreAI handle type"));
  } else {
    EXPECT_THAT(error_msg.get(), HasSubstr("requires macOS 27.0"));
  }
}

TEST(CoreAiRuntimeWrapperDarwinTest,
     ModelLoadFunctionChecksAvailabilityAndHandleType) {
  ScopedErrorMsg error_msg;
  CoreAiModelHandle foreign_handle =
      reinterpret_cast<CoreAiModelHandle>(objc_getClass("NSObject"));
  CoreAiFunctionHandle fn =
      CoreAiModelLoadFunction(foreign_handle, "main", error_msg.out());
  absl::Cleanup destroy_fn = [fn] { CoreAiFunctionDestroy(fn); };

  EXPECT_EQ(fn, nullptr);
  ASSERT_NE(error_msg.get(), nullptr);
  if (__builtin_available(macOS 27.0, iOS 27.0, *)) {
    EXPECT_THAT(error_msg.get(), HasSubstr("Invalid CoreAI handle type"));
  } else {
    EXPECT_THAT(error_msg.get(), HasSubstr("requires macOS 27.0"));
  }
}

TEST(CoreAiRuntimeWrapperDarwinTest, DestroyNullHandlesIsNoOp) {
  CoreAiModelDestroy(nullptr);
  CoreAiFunctionDestroy(nullptr);
  CoreAiBufferDestroy(nullptr);
}

}  // namespace
