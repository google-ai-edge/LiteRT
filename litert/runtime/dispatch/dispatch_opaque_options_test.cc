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

#include "litert/runtime/dispatch/dispatch_opaque_options.h"

#include <cstddef>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "litert/c/litert_common.h"
#include "litert/cc/litert_opaque_options.h"

namespace litert::internal {
namespace {

TEST(DispatchDelegateOptionsTest, Create) {
  auto options = DispatchDelegateOptions::Create();
  ASSERT_TRUE(options);
  ASSERT_TRUE(options->GetAllocBase());
  ASSERT_TRUE(options->GetAllocBaseFd());
  ASSERT_TRUE(options->GetAllocBaseFileOffset());
  ASSERT_TRUE(options->GetAllocBaseSize());
  ASSERT_TRUE(options->HasAllocBaseFileRegion());
}

TEST(DispatchDelegateOptionsTest, CreateFromOpaqueOptions) {
  auto options = DispatchDelegateOptions::Create();
  ASSERT_TRUE(options);

  auto other =
      DispatchDelegateOptions::Create(dynamic_cast<OpaqueOptions&>(*options));
  ASSERT_TRUE(other);

  auto alloc_base = options->GetAllocBase();
  ASSERT_TRUE(alloc_base);

  auto other_alloc_base = other->GetAllocBase();
  ASSERT_TRUE(other_alloc_base);
  ASSERT_EQ(*alloc_base, *other_alloc_base);
}

TEST(DispatchDelegateOptionsTest, SetAllocBase) {
  auto options = DispatchDelegateOptions::Create();
  ASSERT_TRUE(options);

  int dummy_val = 1;
  void* dummy_addr = &dummy_val;

  ASSERT_TRUE(options->SetAllocBase(dummy_addr));
  auto alloc_base = options->GetAllocBase();
  ASSERT_TRUE(alloc_base);
  ASSERT_EQ(*alloc_base, dummy_addr);
}

TEST(DispatchDelegateOptionsTest, SetAllocBaseFd) {
  auto options = DispatchDelegateOptions::Create();
  ASSERT_TRUE(options);

  int dummy_fd = 1;

  ASSERT_TRUE(options->SetAllocBaseFd(dummy_fd));
  auto alloc_base_fd = options->GetAllocBaseFd();
  ASSERT_TRUE(alloc_base_fd);
  ASSERT_EQ(*alloc_base_fd, dummy_fd);
}

TEST(DispatchDelegateOptionsTest, SetAllocBaseOsFileHandle) {
  auto options = DispatchDelegateOptions::Create();
  ASSERT_TRUE(options);

  auto unset = options->GetAllocBaseOsFileHandle();
  ASSERT_TRUE(unset);
  EXPECT_EQ(*unset, nullptr);

  void* const dummy_handle = reinterpret_cast<void*>(0x1234);
  ASSERT_TRUE(options->SetAllocBaseOsFileHandle(dummy_handle));
  auto handle = options->GetAllocBaseOsFileHandle();
  ASSERT_TRUE(handle);
  EXPECT_EQ(*handle, dummy_handle);
}

TEST(DispatchDelegateOptionsTest, GetExecHandleNotFound) {
  auto options = DispatchDelegateOptions::Create();
  ASSERT_TRUE(options);

  auto handle_or = options->GetExecHandle("nonexistent_op");
  ASSERT_TRUE(handle_or.HasValue());
  EXPECT_EQ(handle_or.Value(), nullptr);
}

TEST(DispatchDelegateOptionsTest, AddAndGetExecHandle) {
  auto options = DispatchDelegateOptions::Create();
  ASSERT_TRUE(options);

  int dummy_val = 1;
  void* dummy_addr = &dummy_val;

  auto status = options->AddExecHandle(
      "my_op", reinterpret_cast<LiteRtJitExecutable>(dummy_addr));
  ASSERT_TRUE(status.HasValue());

  auto handle_or = options->GetExecHandle("my_op");
  ASSERT_TRUE(handle_or.HasValue());
  EXPECT_EQ(handle_or.Value(),
            reinterpret_cast<LiteRtJitExecutable>(dummy_addr));
}

TEST(DispatchDelegateOptionsTest, SetAllocBaseFileRegion) {
  auto options = DispatchDelegateOptions::Create();
  ASSERT_TRUE(options);

  constexpr size_t kDummyOffset = 4096;
  constexpr size_t kDummySize = 8192;

  ASSERT_TRUE(options->SetAllocBaseFileOffset(kDummyOffset));
  ASSERT_TRUE(options->SetAllocBaseSize(kDummySize));

  auto alloc_base_file_offset = options->GetAllocBaseFileOffset();
  ASSERT_TRUE(alloc_base_file_offset);
  ASSERT_EQ(*alloc_base_file_offset, kDummyOffset);

  auto alloc_base_size = options->GetAllocBaseSize();
  ASSERT_TRUE(alloc_base_size);
  ASSERT_EQ(*alloc_base_size, kDummySize);

  auto has_alloc_base_file_region = options->HasAllocBaseFileRegion();
  ASSERT_TRUE(has_alloc_base_file_region);
  ASSERT_TRUE(*has_alloc_base_file_region);
}

TEST(DispatchDelegateOptionsTest, ExpectedFunctionNamesDefaultEmpty) {
  auto options = DispatchDelegateOptions::Create();
  ASSERT_TRUE(options);

  auto expected_functions = options->GetExpectedFunctionNames();
  ASSERT_TRUE(expected_functions);
  EXPECT_TRUE(expected_functions->empty());
}

TEST(DispatchDelegateOptionsTest, SetAndGetExpectedFunctionNames) {
  auto options = DispatchDelegateOptions::Create();
  ASSERT_TRUE(options);

  const std::vector<std::string> expected = {"func_a", "func_b", "func_c"};
  ASSERT_TRUE(options->SetExpectedFunctionNames(expected));

  auto expected_functions = options->GetExpectedFunctionNames();
  ASSERT_TRUE(expected_functions);
  EXPECT_EQ(*expected_functions, expected);

  // Clearing back to empty
  ASSERT_TRUE(options->SetExpectedFunctionNames({}));
  expected_functions = options->GetExpectedFunctionNames();
  ASSERT_TRUE(expected_functions);
  EXPECT_TRUE(expected_functions->empty());
}

}  // namespace
}  // namespace litert::internal
