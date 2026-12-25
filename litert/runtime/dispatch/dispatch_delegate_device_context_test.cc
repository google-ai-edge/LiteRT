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

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/no_destructor.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_options.h"
#include "litert/cc/internal/litert_dispatch_delegate.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_options.h"
#include "litert/core/util/flatbuffer_tools.h"
#include "litert/runtime/dispatch/dispatch_opaque_options.h"
#include "litert/runtime/external_litert_buffer_context.h"
#include "litert/runtime/tensor_identifier.h"
#include "litert/test/common.h"
#include "litert/test/matchers.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/c/litert_dispatch_api.h"
#include "tflite/c/c_api_types.h"
#include "tflite/c/common.h"
#include "tflite/interpreter.h"

class LiteRtDispatchDeviceContextT {};

namespace litert {
namespace {

int DeviceContextCreateCount = 0;
int DeviceContextDestroyCount = 0;
int SetModelAllocationTypeCount = 0;
LiteRtModelAllocationType LastModelAllocationType =
    kLiteRtModelAllocationTypeUnknown;

std::vector<std::string>& LastExpectedFunctions() {
  static absl::NoDestructor<std::vector<std::string>> last_expected_functions;
  return *last_expected_functions;
}

LiteRtStatus Initialize(const LiteRtRuntimeContext* runtime_context,
                        LiteRtEnvironment environment, LiteRtOptions options) {
  return kLiteRtStatusOk;
}

LiteRtStatus GetVendorId(const char** vendor_id) {
  *vendor_id = "DeviceContextTest";
  return kLiteRtStatusOk;
}

LiteRtStatus GetBuildId(const char** build_id) {
  *build_id = "DeviceContextTest";
  return kLiteRtStatusOk;
}

LiteRtStatus GetCapabilities(int* capabilities) {
  *capabilities = kLiteRtDispatchCapabilitiesBasic;
  return kLiteRtStatusOk;
}

LiteRtStatus DeviceContextCreate(const LiteRtRuntimeContext* runtime_context,
                                 LiteRtOptions options,
                                 LiteRtDispatchDeviceContext* device_context) {
  ++DeviceContextCreateCount;
  *device_context = new LiteRtDispatchDeviceContextT();
  return kLiteRtStatusOk;
}

LiteRtStatus DeviceContextDestroy(LiteRtDispatchDeviceContext device_context) {
  ++DeviceContextDestroyCount;
  delete device_context;
  return kLiteRtStatusOk;
}

LiteRtStatus DeviceContextSetExpectedFunctions(
    LiteRtDispatchDeviceContext device_context,
    const char* const* function_names, int num_function_names) {
  LastExpectedFunctions().clear();
  for (int i = 0; i < num_function_names; ++i) {
    if (function_names[i]) {
      LastExpectedFunctions().push_back(function_names[i]);
    }
  }
  return kLiteRtStatusOk;
}

LiteRtStatus DeviceContextSetModelAllocationType(
    LiteRtDispatchDeviceContext device_context,
    LiteRtModelAllocationType allocation_type) {
  ++SetModelAllocationTypeCount;
  LastModelAllocationType = allocation_type;
  return kLiteRtStatusOk;
}

LiteRtStatus CheckRuntimeCompatibility(LiteRtApiVersion api_version,
                                       LiteRtEnvironmentOptions env,
                                       LiteRtOptions options) {
  return kLiteRtStatusOk;
}

const LiteRtDispatchInterface_V1 DeviceContextTestInterface = {
    /*.abi_header=*/{
        .struct_size = sizeof(LiteRtDispatchInterface_V1),
        .major_version = 1,
        .minor_version = 2,
        .reserved = 0,
    },
    /*.initialize=*/Initialize,
    /*.get_vendor_id=*/GetVendorId,
    /*.get_build_id=*/GetBuildId,
    /*.get_capabilities=*/GetCapabilities,
    /*.device_context_create=*/DeviceContextCreate,
    /*.device_context_destroy=*/DeviceContextDestroy,
    /*.get_input_requirements=*/nullptr,
    /*.get_output_requirements=*/nullptr,
    /*.register_tensor_buffer=*/nullptr,
    /*.unregister_tensor_buffer=*/nullptr,
    /*.invocation_context_create=*/nullptr,
    /*.invocation_context_destroy=*/nullptr,
    /*.invocation_context_set_scheduling_info=*/nullptr,
    /*.attach_input=*/nullptr,
    /*.attach_output=*/nullptr,
    /*.detach_input=*/nullptr,
    /*.detach_output=*/nullptr,
    /*.invoke=*/nullptr,
    /*.start_metrics_collection=*/nullptr,
    /*.stop_metrics_collection=*/nullptr,
    /*.get_num_metrics=*/nullptr,
    /*.get_metric=*/nullptr,
    /*.destroy_metrics=*/nullptr,
    /*.check_runtime_compatibility=*/CheckRuntimeCompatibility,
    /*.invocation_context_set_options=*/nullptr,
    /*.get_hooks=*/nullptr,
    /*.attach_edge_buffer=*/nullptr,
    /*.detach_edge_buffer=*/nullptr,
    /*.device_context_set_expected_functions=*/
    DeviceContextSetExpectedFunctions,
    /*.device_context_set_model_file=*/nullptr,
    /*.device_context_set_model_allocation_type=*/
    DeviceContextSetModelAllocationType,
};

LiteRtStatus DeviceContextTestQueryInterface(
    LiteRtDispatchInterfaceId interface_id,
    LiteRtApiVersion litert_runtime_version, LiteRtInterface* out_interface) {
  if (litert_runtime_version.major >= 1) {
    if (interface_id == kLiteRtInterfaceBasic) {
      *out_interface = &DeviceContextTestInterface;
      return kLiteRtStatusOk;
    }
  }
  return kLiteRtStatusErrorUnsupported;
}

class StaticLinkedDispatchApiScope {
 public:
  explicit StaticLinkedDispatchApiScope(
      LiteRtDispatchQueryInterfaceT query_interface)
      : previous_query_interface_(LiteRtStaticLinkedDispatchQueryInterface) {
    LiteRtStaticLinkedDispatchQueryInterface = query_interface;
  }

  ~StaticLinkedDispatchApiScope() {
    LiteRtStaticLinkedDispatchQueryInterface = previous_query_interface_;
  }

 private:
  LiteRtDispatchQueryInterfaceT previous_query_interface_;
};

TEST(DispatchDelegateDeviceContextTest,
     MultiSignatureModelUsesSingleDeviceContext) {
  // This test has its own binary because the dispatch API is cached
  // process-wide after initialization.
  StaticLinkedDispatchApiScope static_dispatch_api(
      DeviceContextTestQueryInterface);
  DeviceContextCreateCount = 0;
  DeviceContextDestroyCount = 0;

  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, Options::Create());
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto c_options,
      internal::LiteRtOptionsPtrBuilder::Build(options, env.GetHolder()));

  {
    // The dispatch delegate must be declared before the TFL interpreter so it
    // outlives delegate kernels owned by the interpreter.
    DispatchDelegatePtr dispatch_delegate = {nullptr, nullptr};

    const std::string multi_signature_model_path =
        litert::testing::GetTfliteFilePath("testdata/multi_signatures.bin");
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto flatbuffer, litert::internal::FlatbufferWrapper::CreateFromTflFile(
                             multi_signature_model_path));
    LITERT_ASSERT_OK_AND_ASSIGN(
        litert::testing::TflRuntime::Ptr runtime,
        litert::testing::TflRuntime::CreateFromFlatBuffer(
            std::move(flatbuffer)));
    tflite::Interpreter& interpreter = runtime->Interpreter();

    auto signature_defs = interpreter.signature_keys();
    ASSERT_EQ(signature_defs.size(), 2);

    dispatch_delegate = CreateDispatchDelegatePtr(env.Get(), c_options.get());
    ASSERT_EQ(interpreter.ModifyGraphWithDelegate(dispatch_delegate.get()),
              kTfLiteOk);

    EXPECT_EQ(DeviceContextCreateCount, 1);
    EXPECT_EQ(DeviceContextDestroyCount, 0);
    EXPECT_TRUE(LastExpectedFunctions().empty());
  }

  EXPECT_EQ(DeviceContextCreateCount, 1);
  EXPECT_EQ(DeviceContextDestroyCount, 1);
}

TEST(DispatchDelegateDeviceContextTest,
     ForwardsExpectedFunctionNamesToDeviceContext) {
  StaticLinkedDispatchApiScope static_dispatch_api(
      DeviceContextTestQueryInterface);
  DeviceContextCreateCount = 0;
  DeviceContextDestroyCount = 0;
  LastExpectedFunctions().clear();

  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, Options::Create());
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto c_options,
      internal::LiteRtOptionsPtrBuilder::Build(options, env.GetHolder()));

  LITERT_ASSERT_OK_AND_ASSIGN(auto dispatch_options,
                              internal::DispatchDelegateOptions::Create());
  const std::vector<std::string> expected_functions = {"qnn_partition_0",
                                                       "qnn_partition_1"};
  LITERT_ASSERT_OK(
      dispatch_options.SetExpectedFunctionNames(expected_functions));
  ASSERT_EQ(LiteRtAddOpaqueOptions(c_options.get(), dispatch_options.Release()),
            kLiteRtStatusOk);

  {
    DispatchDelegatePtr dispatch_delegate = {nullptr, nullptr};

    const std::string multi_signature_model_path =
        litert::testing::GetTfliteFilePath("testdata/multi_signatures.bin");
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto flatbuffer, litert::internal::FlatbufferWrapper::CreateFromTflFile(
                             multi_signature_model_path));
    LITERT_ASSERT_OK_AND_ASSIGN(
        litert::testing::TflRuntime::Ptr runtime,
        litert::testing::TflRuntime::CreateFromFlatBuffer(
            std::move(flatbuffer)));
    tflite::Interpreter& interpreter = runtime->Interpreter();

    dispatch_delegate = CreateDispatchDelegatePtr(env.Get(), c_options.get());
    ASSERT_EQ(interpreter.ModifyGraphWithDelegate(dispatch_delegate.get()),
              kTfLiteOk);

    EXPECT_EQ(DeviceContextCreateCount, 1);
    EXPECT_THAT(LastExpectedFunctions(),
                ::testing::ElementsAreArray(expected_functions));
  }

  EXPECT_EQ(DeviceContextCreateCount, 1);
  EXPECT_EQ(DeviceContextDestroyCount, 1);
}

TEST(DispatchDelegateDeviceContextTest,
     ForwardsModelAllocationTypeOncePerDeviceContext) {
  StaticLinkedDispatchApiScope static_dispatch_api(
      DeviceContextTestQueryInterface);

  for (const LiteRtModelAllocationType expected_type :
       {kLiteRtModelAllocationTypeUnknown, kLiteRtModelAllocationTypeHostMemory,
        kLiteRtModelAllocationTypeFileBackedMmap}) {
    DeviceContextCreateCount = 0;
    DeviceContextDestroyCount = 0;
    SetModelAllocationTypeCount = 0;
    LastModelAllocationType = kLiteRtModelAllocationTypeUnknown;

    LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
    LITERT_ASSERT_OK_AND_ASSIGN(auto options, Options::Create());
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto c_options,
        internal::LiteRtOptionsPtrBuilder::Build(options, env.GetHolder()));

    {
      DispatchDelegatePtr dispatch_delegate = {nullptr, nullptr};

      const std::string multi_signature_model_path =
          litert::testing::GetTfliteFilePath("testdata/multi_signatures.bin");
      LITERT_ASSERT_OK_AND_ASSIGN(
          auto flatbuffer, litert::internal::FlatbufferWrapper::CreateFromTflFile(
                               multi_signature_model_path));
      LITERT_ASSERT_OK_AND_ASSIGN(
          litert::testing::TflRuntime::Ptr runtime,
          litert::testing::TflRuntime::CreateFromFlatBuffer(
              std::move(flatbuffer)));
      tflite::Interpreter& interpreter = runtime->Interpreter();

      auto buffer_context =
          std::make_unique<LiteRtExternalLiteRtBufferContextT>(
              env.Get(),
              [](const TfLiteOpaqueTensor*) -> internal::TfLiteTensorIdentifier {
                return {-1, -1};
              });
      buffer_context->SetModelAllocationType(expected_type);
      interpreter.SetExternalContext(kTfLiteLiteRtBufferContext,
                                     buffer_context.get());

      dispatch_delegate = CreateDispatchDelegatePtr(env.Get(), c_options.get());
      ASSERT_EQ(interpreter.ModifyGraphWithDelegate(dispatch_delegate.get()),
                kTfLiteOk);

      EXPECT_EQ(DeviceContextCreateCount, 1);
      // Multi-signature model has 2 subgraphs, but model allocation type must
      // only be forwarded once per device context.
      EXPECT_EQ(SetModelAllocationTypeCount, 1);
      EXPECT_EQ(LastModelAllocationType, expected_type);
    }

    EXPECT_EQ(DeviceContextCreateCount, 1);
    EXPECT_EQ(DeviceContextDestroyCount, 1);
  }
}

}  // namespace
}  // namespace litert
