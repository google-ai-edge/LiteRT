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

#include "litert/vendors/google_tensor/dispatch/dispatch_api_utils.h"

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/optional_ref.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/cc/internal/litert_dispatch_delegate_vendor_options.h"
#include "litert/cc/internal/litert_handle.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_opaque_options.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/options/litert_google_tensor_options.h"
#include "litert/test/matchers.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/google_tensor/dispatch/dispatch_api_test_fixtures.h"
#include "litert/vendors/google_tensor/dispatch/litert_dispatch_device_context.h"
#include "litert/vendors/google_tensor/dispatch/litert_dispatch_graph.h"
#include "litert/vendors/google_tensor/dispatch/litert_dispatch_invocation_context.h"
#include "litert/vendors/google_tensor/dispatch/sb_api.h"

namespace litert::google_tensor {
namespace {

TEST(DispatchApiUtilsTest, ToThrNodeId) {
  ThrNodeId id0 = ToThrNodeId(0);
  EXPECT_STREQ(id0, "node_0");

  ThrNodeId id10 = ToThrNodeId(10);
  EXPECT_STREQ(id10, "node_10");

  // Verify pointer stability (same pointer returned on repeated calls).
  EXPECT_EQ(ToThrNodeId(10), id10);
}

TEST(DispatchApiUtilsTest, ToThrEdgeId) {
  ThrEdgeId id0 = ToThrEdgeId(0);
  EXPECT_STREQ(id0, "edge_0");

  ThrEdgeId id42 = ToThrEdgeId(42);
  EXPECT_STREQ(id42, "edge_42");

  // Verify pointer stability.
  EXPECT_EQ(ToThrEdgeId(42), id42);
}

TEST(DispatchApiUtilsTest, IsPortCoherent) {
  std::vector<internal::TensorPortMapping> ports = {
      {"input_0", 0},
      {"input_1", 1},
      {"intermediate", 2},
  };

  TensorCoherencyMap coherency_map = {
      {{"serving_default", "input_0"}, true},
      {{"serving_default", "input_1"}, false},
  };

  EXPECT_TRUE(IsPortCoherent(/*port_index=*/0, ports, &coherency_map,
                             "serving_default"));
  EXPECT_FALSE(IsPortCoherent(/*port_index=*/1, ports, &coherency_map,
                              "serving_default"));
  EXPECT_FALSE(IsPortCoherent(/*port_index=*/2, ports, &coherency_map,
                              "serving_default"));
  EXPECT_FALSE(IsPortCoherent(/*port_index=*/99, ports, &coherency_map,
                              "serving_default"));
  EXPECT_FALSE(IsPortCoherent(/*port_index=*/0, ports, &coherency_map,
                              "other_signature"));
  EXPECT_FALSE(
      IsPortCoherent(/*port_index=*/0, ports, &coherency_map, std::nullopt));
  EXPECT_FALSE(IsPortCoherent(/*port_index=*/0, ports, &coherency_map, ""));
  EXPECT_FALSE(IsPortCoherent(/*port_index=*/0, ports,
                              /*coherency_map=*/nullptr, "serving_default"));
  EXPECT_FALSE(IsPortCoherent(/*port_index=*/0, /*tensor_ports=*/{},
                              &coherency_map, "serving_default"));
}

using DispatchApiUtilsFixtureTest = testing::DispatchApiTest;

TEST_F(DispatchApiUtilsFixtureTest, FindDispatchDelegateVendorOptionsSuccess) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto cc_options, Options::Create());

  internal::DispatchDelegateVendorOptions vendor_options;
  internal::FunctionMapping mapping;
  mapping.function_name = "test_function";
  mapping.signature_name = "serving_default";
  mapping.input_tensor_ports.push_back({"input_tensor_0", 0});
  mapping.output_tensor_ports.push_back({"output_tensor_0", 0});
  vendor_options.AddFunctionMapping(std::move(mapping));

  const char* identifier = nullptr;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  LITERT_ASSERT_OK(vendor_options.GetOpaqueOptionsData(&identifier, &payload,
                                                       &payload_deleter));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto opaque_options,
      OpaqueOptions::Create(identifier, payload, payload_deleter));
  EXPECT_TRUE(cc_options.AddOpaqueOptions(std::move(opaque_options)));

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto litert_c_options,
      internal::LiteRtOptionsPtrBuilder::Build(cc_options, env.GetHolder()));

  LiteRtDispatchDeviceContext custom_context;
  LITERT_ASSERT_OK(LiteRtDispatchDeviceContextCreate(
      LrtGetRuntimeContext(), litert_c_options.get(), &custom_context));

  // Test direct lookup with runtime context and options.
  std::optional<internal::DispatchDelegateVendorOptions> direct_result =
      FindDispatchDelegateVendorOptions(LrtGetRuntimeContext(),
                                        litert_c_options.get());
  ASSERT_TRUE(direct_result.has_value());
  EXPECT_EQ(direct_result->FunctionMappings().size(), 1);

  // Test options parsed and stored on device context.
  absl::optional_ref<const internal::DispatchDelegateVendorOptions> result =
      custom_context->GetDispatchDelegateVendorOptions();
  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->FunctionMappings().size(), 1);
  EXPECT_EQ(result->FunctionMappings()[0].function_name, "test_function");
  EXPECT_EQ(result->FunctionMappings()[0].signature_name, "serving_default");
  ASSERT_EQ(result->FunctionMappings()[0].input_tensor_ports.size(), 1);
  EXPECT_EQ(result->FunctionMappings()[0].input_tensor_ports[0].tensor_name,
            "input_tensor_0");
  EXPECT_EQ(result->FunctionMappings()[0].input_tensor_ports[0].port_index, 0);
  ASSERT_EQ(result->FunctionMappings()[0].output_tensor_ports.size(), 1);
  EXPECT_EQ(result->FunctionMappings()[0].output_tensor_ports[0].tensor_name,
            "output_tensor_0");
  EXPECT_EQ(result->FunctionMappings()[0].output_tensor_ports[0].port_index, 0);

  LITERT_ASSERT_OK(LiteRtDispatchDeviceContextDestroy(custom_context));
}

TEST_F(DispatchApiUtilsFixtureTest,
       FindDispatchDelegateVendorOptionsMissingDiscriminator) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto cc_options, Options::Create());

  // Add an opaque option with an unrelated discriminator.
  const char* different_identifier = "unrelated_vendor_options";
  static char dummy_payload[] = "foo = 1";
  auto noop_deleter = [](void*) {};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto opaque_options,
      OpaqueOptions::Create(different_identifier, dummy_payload, noop_deleter));
  EXPECT_TRUE(cc_options.AddOpaqueOptions(std::move(opaque_options)));

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto litert_c_options,
      internal::LiteRtOptionsPtrBuilder::Build(cc_options, env.GetHolder()));

  LiteRtDispatchDeviceContext custom_context;
  LITERT_ASSERT_OK(LiteRtDispatchDeviceContextCreate(
      LrtGetRuntimeContext(), litert_c_options.get(), &custom_context));

  auto result = custom_context->GetDispatchDelegateVendorOptions();
  EXPECT_FALSE(result.has_value());

  LITERT_ASSERT_OK(LiteRtDispatchDeviceContextDestroy(custom_context));
}

TEST_F(DispatchApiUtilsFixtureTest, AnnotateCoherencyEdgesSuccess) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto cc_options, Options::Create());

  // Configure GoogleTensorOptions coherency preference.
  LITERT_ASSERT_OK_AND_ASSIGN(auto tensor_options,
                              GoogleTensorOptions::Create());
  tensor_options.SetInputCoherency("serving_default", "in_coherent", true);
  tensor_options.SetInputCoherency("serving_default", "in_non_coherent", false);
  tensor_options.SetOutputCoherency("serving_default", "out_coherent", true);

  const char* tensor_identifier = nullptr;
  void* tensor_payload = nullptr;
  void (*tensor_payload_deleter)(void*) = nullptr;
  LITERT_ASSERT_OK(tensor_options.GetOpaqueOptionsData(
      &tensor_identifier, &tensor_payload, &tensor_payload_deleter));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto tensor_opaque_options,
      OpaqueOptions::Create(tensor_identifier, tensor_payload,
                            tensor_payload_deleter));
  EXPECT_TRUE(cc_options.AddOpaqueOptions(std::move(tensor_opaque_options)));

  // Configure DispatchDelegateVendorOptions mapping.
  internal::DispatchDelegateVendorOptions vendor_options;
  internal::FunctionMapping mapping;
  mapping.function_name = "test_func";
  mapping.signature_name = "serving_default";
  mapping.input_tensor_ports.push_back({"in_coherent", 0});
  mapping.input_tensor_ports.push_back({"in_non_coherent", 1});
  mapping.output_tensor_ports.push_back({"out_coherent", 0});
  vendor_options.AddFunctionMapping(std::move(mapping));

  const char* vendor_options_identifier = nullptr;
  void* vendor_options_payload = nullptr;
  void (*vendor_options_payload_deleter)(void*) = nullptr;
  LITERT_ASSERT_OK(vendor_options.GetOpaqueOptionsData(
      &vendor_options_identifier, &vendor_options_payload,
      &vendor_options_payload_deleter));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto vendor_opaque_options,
      OpaqueOptions::Create(vendor_options_identifier, vendor_options_payload,
                            vendor_options_payload_deleter));
  EXPECT_TRUE(cc_options.AddOpaqueOptions(std::move(vendor_opaque_options)));

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto litert_c_options,
      internal::LiteRtOptionsPtrBuilder::Build(cc_options, env.GetHolder()));

  LiteRtDispatchDeviceContext custom_context;
  LITERT_ASSERT_OK(LiteRtDispatchDeviceContextCreate(
      LrtGetRuntimeContext(), litert_c_options.get(), &custom_context));

  LiteRtDispatchGraph graph;
  LITERT_ASSERT_OK(LiteRtDispatchGraphCreate(custom_context, &graph));

  // Set up 2 inputs and 1 output on the graph.
  LITERT_ASSERT_OK(graph->AddEdge(0));
  LITERT_ASSERT_OK(graph->ConnectGraphInput(0, 0));
  LITERT_ASSERT_OK(graph->AddEdge(1));
  LITERT_ASSERT_OK(graph->ConnectGraphInput(1, 1));
  LITERT_ASSERT_OK(graph->AddEdge(2));
  LITERT_ASSERT_OK(graph->ConnectGraphOutput(0, 2));

  LITERT_ASSERT_OK(AnnotateCoherencyEdges(custom_context, "test_func",
                                          /*num_inputs=*/2, /*num_outputs=*/1,
                                          graph));

  bool is_coherent = false;
  LITERT_ASSERT_OK(graph->IsInputCoherent(0, is_coherent));
  EXPECT_TRUE(is_coherent);
  LITERT_ASSERT_OK(graph->IsInputCoherent(1, is_coherent));
  EXPECT_FALSE(is_coherent);
  LITERT_ASSERT_OK(graph->IsOutputCoherent(0, is_coherent));
  EXPECT_TRUE(is_coherent);

  LITERT_ASSERT_OK(LiteRtDispatchGraphDestroy(graph));
  LITERT_ASSERT_OK(LiteRtDispatchDeviceContextDestroy(custom_context));
}

using DispatchApiRunOptionsTest = testing::SimpleModelTest;

Expected<internal::LiteRtOptionsPtr> BuildGtCAPIOptions(
    LiteRtEnvironment env, GoogleTensorOptions::PerformanceMode mode) {
  LITERT_ASSIGN_OR_RETURN(auto cc_options, Options::Create());
  LITERT_ASSIGN_OR_RETURN(auto& gt,
                          cc_options.GetOptions<GoogleTensorOptions>());
  gt.SetPerformanceMode(mode);
  auto env_wrap = Environment::WrapCObject(env, OwnHandle::kNo);
  return internal::LiteRtOptionsPtrBuilder::Build(cc_options,
                                                  env_wrap.GetHolder());
}

TEST_F(DispatchApiRunOptionsTest, PerInvokePerformanceModeLifecycle) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto saver_opts,
      BuildGtCAPIOptions(env(),
                         GoogleTensorOptions::PerformanceMode::kPowerSaver));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto burst_opts,
      BuildGtCAPIOptions(env(), GoogleTensorOptions::PerformanceMode::kBurst));

  LiteRtDispatchDeviceContext custom_context = nullptr;
  LITERT_ASSERT_OK(LiteRtDispatchDeviceContextCreate(
      LrtGetRuntimeContext(), saver_opts.get(), &custom_context));

  LiteRtDispatchInvocationContext icontext = nullptr;
  LITERT_ASSERT_OK(LiteRtDispatchInvocationContextCreate(
      LrtGetRuntimeContext(), custom_context,
      kLiteRtDispatchExecutableTypeMlModel, &model_bytecode(),
      /*function_name=*/nullptr, /*num_inputs=*/2, /*num_outputs=*/1,
      &icontext));
  EXPECT_EQ(icontext->graph()->GetAppliedAnnotation("edgetpu_performance_mode"),
            "1");

  LITERT_ASSERT_OK(
      LiteRtDispatchInvocationContextSetOptions(icontext, burst_opts.get()));
  EXPECT_EQ(icontext->graph()->GetAppliedAnnotation("edgetpu_performance_mode"),
            "5");
  EXPECT_TRUE(
      icontext->graph()->IsAnnotationSynced("edgetpu_performance_mode"));

  // Creating a shared-graph sibling while an override is active invalidates
  // sync state so re-applying the same override pushes to the new sibling.
  LiteRtDispatchInvocationContext sibling = nullptr;
  LITERT_ASSERT_OK(LiteRtDispatchInvocationContextCreateFromGraph(
      custom_context, icontext->graph(), &sibling));
  EXPECT_EQ(icontext->graph()->GetAppliedAnnotation("edgetpu_performance_mode"),
            "5");
  EXPECT_FALSE(
      icontext->graph()->IsAnnotationSynced("edgetpu_performance_mode"));
  LITERT_ASSERT_OK(
      LiteRtDispatchInvocationContextSetOptions(sibling, burst_opts.get()));
  EXPECT_EQ(icontext->graph()->GetAppliedAnnotation("edgetpu_performance_mode"),
            "5");
  EXPECT_TRUE(
      icontext->graph()->IsAnnotationSynced("edgetpu_performance_mode"));

  // Clearing sibling options restores the baseline; Invoke and InvokeAsync each
  // sync the shared graph to the invoking context's options.
  LITERT_ASSERT_OK(
      LiteRtDispatchInvocationContextSetOptions(sibling, nullptr));
  EXPECT_EQ(icontext->graph()->GetAppliedAnnotation("edgetpu_performance_mode"),
            "1");
  LiteRtEvent out_event = nullptr;
  (void)icontext->InvokeAsync(absl::MakeSpan(&out_event, 1));
  EXPECT_EQ(icontext->graph()->GetAppliedAnnotation("edgetpu_performance_mode"),
            "5");
  (void)sibling->InvokeAsync(absl::MakeSpan(&out_event, 1));
  EXPECT_EQ(icontext->graph()->GetAppliedAnnotation("edgetpu_performance_mode"),
            "1");
  (void)icontext->Invoke();
  EXPECT_EQ(icontext->graph()->GetAppliedAnnotation("edgetpu_performance_mode"),
            "5");

  // Clearing run options restores the compilation baseline.
  LITERT_ASSERT_OK(
      LiteRtDispatchInvocationContextSetOptions(icontext, nullptr));
  EXPECT_EQ(icontext->graph()->GetAppliedAnnotation("edgetpu_performance_mode"),
            "1");

  LITERT_ASSERT_OK(LiteRtDispatchInvocationContextDestroy(sibling));
  LITERT_ASSERT_OK(LiteRtDispatchInvocationContextDestroy(icontext));
  LITERT_ASSERT_OK(LiteRtDispatchDeviceContextDestroy(custom_context));

  // Default graph falls back to kBalanced ("2") when cleared.
  LiteRtDispatchInvocationContext default_icontext = nullptr;
  LITERT_ASSERT_OK(LiteRtDispatchInvocationContextCreate(
      LrtGetRuntimeContext(), device_context(),
      kLiteRtDispatchExecutableTypeMlModel, &model_bytecode(),
      /*function_name=*/nullptr, /*num_inputs=*/2, /*num_outputs=*/1,
      &default_icontext));
  LITERT_ASSERT_OK(LiteRtDispatchInvocationContextSetOptions(
      default_icontext, burst_opts.get()));
  EXPECT_EQ(default_icontext->graph()->GetAppliedAnnotation(
                "edgetpu_performance_mode"),
            "5");
  LITERT_ASSERT_OK(
      LiteRtDispatchInvocationContextSetOptions(default_icontext, nullptr));
  EXPECT_EQ(default_icontext->graph()->GetAppliedAnnotation(
                "edgetpu_performance_mode"),
            "2");
  LITERT_ASSERT_OK(LiteRtDispatchInvocationContextDestroy(default_icontext));
}

TEST_F(DispatchApiRunOptionsTest,
       SetRunOptionsHandlesNullRuntimeContextAndFindError) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto burst_opts,
      BuildGtCAPIOptions(env(), GoogleTensorOptions::PerformanceMode::kBurst));

  // Device context created without runtime_context rejects non-null options.
  LiteRtDispatchDeviceContext null_rc_context = nullptr;
  LITERT_ASSERT_OK(LiteRtDispatchDeviceContextCreate(
      /*runtime_context=*/nullptr, /*options=*/nullptr, &null_rc_context));
  LiteRtDispatchInvocationContext null_rc_icontext = nullptr;
  LITERT_ASSERT_OK(LiteRtDispatchInvocationContextCreate(
      /*runtime_context=*/nullptr, null_rc_context,
      kLiteRtDispatchExecutableTypeMlModel, &model_bytecode(),
      /*function_name=*/nullptr, /*num_inputs=*/2, /*num_outputs=*/1,
      &null_rc_icontext));
  EXPECT_EQ(LiteRtDispatchInvocationContextSetOptions(null_rc_icontext,
                                                      nullptr),
            kLiteRtStatusOk);
  EXPECT_EQ(LiteRtDispatchInvocationContextSetOptions(null_rc_icontext,
                                                      burst_opts.get()),
            kLiteRtStatusErrorInvalidArgument);
  LITERT_ASSERT_OK(LiteRtDispatchInvocationContextDestroy(null_rc_icontext));
  LITERT_ASSERT_OK(LiteRtDispatchDeviceContextDestroy(null_rc_context));

  // Non-NotFound error from find_opaque_options_data is surfaced even when
  // payload remains null.
  LiteRtRuntimeContext failing_rc = *LrtGetRuntimeContext();
  failing_rc.find_opaque_options_data = [](LiteRtOpaqueOptions, const char*,
                                           void**) -> LiteRtStatus {
    return kLiteRtStatusErrorRuntimeFailure;
  };
  LiteRtDispatchDeviceContext failing_context = nullptr;
  LITERT_ASSERT_OK(LiteRtDispatchDeviceContextCreate(
      &failing_rc, /*options=*/nullptr, &failing_context));
  LiteRtDispatchInvocationContext failing_icontext = nullptr;
  LITERT_ASSERT_OK(LiteRtDispatchInvocationContextCreate(
      &failing_rc, failing_context, kLiteRtDispatchExecutableTypeMlModel,
      &model_bytecode(), /*function_name=*/nullptr, /*num_inputs=*/2,
      /*num_outputs=*/1, &failing_icontext));
  EXPECT_EQ(LiteRtDispatchInvocationContextSetOptions(failing_icontext,
                                                      burst_opts.get()),
            kLiteRtStatusErrorRuntimeFailure);
  LITERT_ASSERT_OK(LiteRtDispatchInvocationContextDestroy(failing_icontext));
  LITERT_ASSERT_OK(LiteRtDispatchDeviceContextDestroy(failing_context));
}

}  // namespace
}  // namespace litert::google_tensor
