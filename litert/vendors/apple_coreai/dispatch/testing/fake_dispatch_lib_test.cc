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

// Checks that `libLiteRtDispatch_AppleCoreAI_Test.so` exports only the LiteRT
// dispatch entry point. Everything it links statically must stay local:
// exported copies of absl or LiteRT globals interpose with the copies already
// loaded in the host process, which AddressSanitizer reports as an ODR
// violation when LiteRT `dlopen`s the library (b/586566985).

#include <dlfcn.h>

#include <string>

#include <gtest/gtest.h>
#include "litert/c/litert_common.h"
#include "litert/test/common.h"
#include "litert/vendors/c/litert_dispatch_api.h"

namespace {

class FakeDispatchLibTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const std::string path = litert::testing::GetLiteRtPath(
                                 "vendors/apple_coreai/dispatch/testing") +
                             "/libLiteRtDispatch_AppleCoreAI_Test.so";
    dlerror();
    handle_ = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    const char* error = dlerror();
    ASSERT_NE(handle_, nullptr)
        << "dlopen(" << path << ") failed: " << (error ? error : "(unknown)");
  }

  void TearDown() override {
    if (handle_ != nullptr) {
      dlclose(handle_);
    }
  }

  void* handle_ = nullptr;
};

TEST_F(FakeDispatchLibTest, ExportsDispatchEntryPoint) {
  dlerror();
  auto* query_interface = reinterpret_cast<LiteRtDispatchQueryInterfaceT>(
      dlsym(handle_, "LiteRtDispatchQueryInterface"));
  const char* error = dlerror();
  ASSERT_NE(query_interface, nullptr)
      << "dlsym(LiteRtDispatchQueryInterface) failed: "
      << (error ? error : "(unknown)");

  constexpr LiteRtApiVersion kRuntimeVersion = {
      LITERT_DISPATCH_ABI_VERSION_MAJOR,
      LITERT_DISPATCH_ABI_VERSION_MINOR,
      LITERT_DISPATCH_ABI_VERSION_PATCH,
  };
  LiteRtInterface raw_basic = nullptr;
  ASSERT_EQ(query_interface(kLiteRtInterfaceBasic, kRuntimeVersion, &raw_basic),
            kLiteRtStatusOk);
  ASSERT_NE(raw_basic, nullptr);
  const auto* basic = static_cast<const LiteRtDispatchInterface_V1*>(raw_basic);
  EXPECT_EQ(basic->abi_header.struct_size, sizeof(LiteRtDispatchInterface_V1));
  EXPECT_EQ(basic->abi_header.major_version, 1);
  ASSERT_NE(basic->get_vendor_id, nullptr);
  const char* vendor_id = nullptr;
  ASSERT_EQ(basic->get_vendor_id(&vendor_id), kLiteRtStatusOk);
  EXPECT_STREQ(vendor_id, "Apple");
}

TEST_F(FakeDispatchLibTest, HidesFakeCoreAiRuntimeAbi) {
  // `extern "C"` symbols defined by `fake_coreai_runtime`.
  EXPECT_EQ(dlsym(handle_, "CoreAiModelLoad"), nullptr);
  EXPECT_EQ(dlsym(handle_, "CoreAiFunctionRunBuffers"), nullptr);
}

TEST_F(FakeDispatchLibTest, HidesStaticallyLinkedLitertInternals) {
  // `extern "C"` LiteRT symbols statically linked via `dispatch_api_cc`.
  EXPECT_EQ(dlsym(handle_, "LiteRtGetDefaultLogger"), nullptr);
  EXPECT_EQ(dlsym(handle_, "LrtCreateAppleCoreAiOptionsFromToml"), nullptr);
}

TEST_F(FakeDispatchLibTest, HidesStaticallyLinkedAbslGlobals) {
  // The `extern "C"` absl global from the original ASan ODR report.
  EXPECT_EQ(dlsym(handle_, "kVersionStampPrecookedClientInfoStr"), nullptr);
}

}  // namespace
