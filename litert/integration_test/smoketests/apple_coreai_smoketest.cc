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

#include <string>
#include <utility>

#include <gtest/gtest.h>
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/cc/internal/litert_shared_library.h"
#include "litert/cc/litert_expected.h"
#include "litert/test/common.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/c/litert_dispatch_api.h"

namespace litert::test {
namespace {

// Runfiles path of the dispatch library, relative to the LiteRT root.
constexpr absl::string_view kAppleCoreAiDispatch =
    "vendors/apple_coreai/dispatch/libLiteRtDispatch_AppleCoreAI.dylib";

SharedLibrary LoadAppleCoreAiDispatch() {
  const std::string path = testing::GetLiteRtPath(kAppleCoreAiDispatch);
  Expected<SharedLibrary> dlib =
      SharedLibrary::Load(path, RtldFlags::Default());
  EXPECT_TRUE(dlib.HasValue()) << path << ": " << dlib.Error().Message();
  return dlib.HasValue() ? std::move(*dlib) : SharedLibrary();
}

TEST(AppleCoreAiSmokeTest, LoadDispatchLibrary) {
  EXPECT_TRUE(LoadAppleCoreAiDispatch().Loaded());
}

TEST(AppleCoreAiSmokeTest, ExportsOnlyTheDispatchEntryPoint) {
  SharedLibrary dlib = LoadAppleCoreAiDispatch();
  ASSERT_TRUE(dlib.Loaded());
  EXPECT_TRUE(dlib.LookupSymbol<void*>(kLiteRtDispatchQueryInterface.data())
                  .HasValue());
  // Statically linked LiteRT and absl symbols.
  for (const char* symbol :
       {"LiteRtGetDefaultLogger", "LrtCreateAppleCoreAiOptionsFromToml",
        "kVersionStampPrecookedClientInfoStr"}) {
    EXPECT_FALSE(dlib.LookupSymbol<void*>(symbol).HasValue()) << symbol;
  }
}

TEST(AppleCoreAiSmokeTest, DeviceContextLifecycle) {
  SharedLibrary dlib = LoadAppleCoreAiDispatch();
  ASSERT_TRUE(dlib.Loaded());

  Expected<LiteRtDispatchQueryInterfaceT> query_interface =
      dlib.LookupSymbol<LiteRtDispatchQueryInterfaceT>(
          kLiteRtDispatchQueryInterface.data());
  ASSERT_TRUE(query_interface.HasValue());

  constexpr LiteRtApiVersion kRuntimeVersion = {
      LITERT_DISPATCH_ABI_VERSION_MAJOR, LITERT_DISPATCH_ABI_VERSION_MINOR,
      LITERT_DISPATCH_ABI_VERSION_PATCH};
  LiteRtInterface raw_interface = nullptr;
  ASSERT_EQ((*query_interface)(kLiteRtInterfaceBasic, kRuntimeVersion,
                               &raw_interface),
            kLiteRtStatusOk);
  ASSERT_NE(raw_interface, nullptr);
  const LiteRtDispatchInterface_V1& interface =
      *static_cast<const LiteRtDispatchInterface_V1*>(raw_interface);
  EXPECT_EQ(interface.abi_header.struct_size,
            sizeof(LiteRtDispatchInterface_V1));
  EXPECT_EQ(interface.abi_header.major_version, 1);

  const LiteRtRuntimeContext* runtime_context = LrtGetRuntimeContext();
  ASSERT_EQ(interface.initialize(runtime_context, /*environment=*/nullptr,
                                 /*options=*/nullptr),
            kLiteRtStatusOk);

  const char* vendor_id = nullptr;
  ASSERT_EQ(interface.get_vendor_id(&vendor_id), kLiteRtStatusOk);
  EXPECT_STREQ(vendor_id, "Apple");

  int capabilities = 0;
  ASSERT_EQ(interface.get_capabilities(&capabilities), kLiteRtStatusOk);
  EXPECT_TRUE(capabilities & kLiteRtDispatchCapabilitiesBasic);

  LiteRtDispatchDeviceContext device_context = nullptr;
  ASSERT_EQ(interface.device_context_create(runtime_context,
                                            /*options=*/nullptr,
                                            &device_context),
            kLiteRtStatusOk);
  ASSERT_NE(device_context, nullptr);
  EXPECT_EQ(interface.device_context_destroy(device_context), kLiteRtStatusOk);
}

}  // namespace
}  // namespace litert::test
