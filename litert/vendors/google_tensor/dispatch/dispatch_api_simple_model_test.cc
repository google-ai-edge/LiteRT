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

#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "third_party/darwinn/driver_shared/fence/fence_test_util.h"
#include "litert/c/internal/litert_logging.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_event.h"
#include "litert/c/litert_event_type.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/c/options/google/litert_google_tensor_privileged_options.h"
#include "litert/test/matchers.h"
#include "litert/test/testdata/simple_model_test_vectors.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/google_tensor/dispatch/dispatch_api_test_fixtures.h"
#include "thread/thread_manager.h"

namespace fence_util = ::platforms::darwinn::fence_util;

using ::litert::google_tensor::testing::SimpleModelTest;
using ::testing::Combine;
using ::testing::Pointwise;
using ::testing::Values;

// Specifies how to create an invocation context.
enum class IContextCreateMode {
  kInterface,       // Use the standard interface.
  kGraphInterface,  // Use the graph interface.
};

template <typename Sink>
void AbslStringify(Sink& sink, IContextCreateMode mode) {
  switch (mode) {
    case IContextCreateMode::kInterface:
      sink.Append("kInterface");
      break;
    case IContextCreateMode::kGraphInterface:
      sink.Append("kGraphInterface");
      break;
  }
}

// Specifies how to invoke an invocation context.
enum class IContextInvokeMode {
  kSync,   // Invoke synchronously.
  kAsync,  // Invoke asynchronously.
};

template <typename Sink>
void AbslStringify(Sink& sink, IContextInvokeMode mode) {
  switch (mode) {
    case IContextInvokeMode::kSync:
      sink.Append("kSync");
      break;
    case IContextInvokeMode::kAsync:
      sink.Append("kAsync");
      break;
  }
}

// A helper type alias that comprises the parameters for testing the
// "simple model" end-to-end:
//
//  0. How to create the invocation context.
//  1. Whether to attach input events or not.
//  2. How to invoke the invocation context.
using SimpleModelEndToEndTestParams =
    std::tuple<IContextCreateMode, bool, IContextInvokeMode>;

std::string SimpleModelEndToEndTestParamsToStr(
    const ::testing::TestParamInfo<SimpleModelEndToEndTestParams>& info) {
  return absl::StrFormat(
      "iContextCreateMode_%v__withInputEvents_%d__iContextInvokeMode_%v",
      std::get<0>(info.param), std::get<1>(info.param),
      std::get<2>(info.param));
}

// A helper test fixture that parameterizes the `SimpleModelTest` fixture
// for end-to-end testing.
class SimpleModelEndToEndTest
    : public SimpleModelTest,
      public ::testing::WithParamInterface<SimpleModelEndToEndTestParams> {};

TEST_P(SimpleModelEndToEndTest, Succeeds) {
  IContextCreateMode icontext_create_mode = std::get<0>(GetParam());
  bool attach_input_events = std::get<1>(GetParam());
  IContextInvokeMode icontext_invoke_mode = std::get<2>(GetParam());

  // A helper struct to hold state that is exclusive to the Graph interface.
  struct GraphInterfaceExclusiveState {
    LiteRtDispatchExecutableHandle exec_handle;
    LiteRtDispatchGraph graph;
  };

  // A helper struct to hold state that is exclusive to attaching input events.
  struct AttachInputEventsExclusiveState {
    std::shared_ptr<fence_util::TestKernelFence> input_fence_0;
    LiteRtEvent input_event_0;
    std::shared_ptr<fence_util::TestKernelFence> input_fence_1;
    LiteRtEvent input_event_1;
  };

  int capabilities;
  LITERT_ASSERT_OK(LiteRtDispatchGetCapabilities(&capabilities));

  std::optional<GraphInterfaceExclusiveState> graph_interface_state;
  LiteRtDispatchInvocationContext invocation_context;

  switch (icontext_create_mode) {
    case IContextCreateMode::kInterface:
      LITERT_ASSERT_OK(LiteRtDispatchInvocationContextCreate(
          LrtGetRuntimeContext(), device_context(),
          kLiteRtDispatchExecutableTypeMlModel, &model_bytecode(),
          /*function_name=*/nullptr,
          /*num_inputs=*/2, /*num_outputs=*/1, &invocation_context));
      break;
    case IContextCreateMode::kGraphInterface:
      if ((capabilities & kLiteRtDispatchCapabilitiesGraph) == 0) {
        GTEST_SKIP() << "Graph API is not supported";
      }

      LiteRtDispatchExecutableHandle exec_handle;
      LITERT_ASSERT_OK(LiteRtDispatchLoadExecutable(
          device_context(), kLiteRtDispatchExecutableTypeMlModel,
          &model_bytecode(), &exec_handle));

      LiteRtDispatchGraph graph;
      LITERT_ASSERT_OK(LiteRtDispatchGraphCreate(device_context(), &graph));

      LITERT_ASSERT_OK(LiteRtDispatchAddNode(graph, /*node_id=*/0,
                                             kLiteRtDispatchNodeTypeNpu));
      LITERT_ASSERT_OK(LiteRtDispatchAddEdge(graph, /*edge_id=*/0));
      LITERT_ASSERT_OK(LiteRtDispatchAddEdge(graph, /*edge_id=*/1));
      LITERT_ASSERT_OK(LiteRtDispatchAddEdge(graph, /*edge_id=*/2));

      LITERT_ASSERT_OK(LiteRtDispatchAssignNodeFunction(
          graph, /*node_id=*/0, exec_handle, /*function_name=*/nullptr));

      LITERT_ASSERT_OK(LiteRtDispatchConnectNodeInput(
          graph, /*node_id=*/0, /*input_index=*/0, /*edge_id=*/0));
      LITERT_ASSERT_OK(LiteRtDispatchConnectNodeInput(
          graph, /*node_id=*/0, /*input_index=*/1, /*edge_id=*/1));
      LITERT_ASSERT_OK(LiteRtDispatchConnectNodeOutput(
          graph, /*node_id=*/0, /*output_index=*/0, /*edge_id=*/2));

      LITERT_ASSERT_OK(LiteRtDispatchConnectGraphInput(graph, /*input_index=*/0,
                                                       /*edge_id=*/0));
      LITERT_ASSERT_OK(LiteRtDispatchConnectGraphInput(graph, /*input_index=*/1,
                                                       /*edge_id=*/1));
      LITERT_ASSERT_OK(LiteRtDispatchConnectGraphOutput(
          graph, /*output_index=*/0, /*edge_id=*/2));

      LITERT_ASSERT_OK(LiteRtDispatchInvocationContextCreateFromGraph(
          device_context(), graph, &invocation_context));

      graph_interface_state.emplace(exec_handle, graph);
      break;
  }

  LiteRtTensorBufferRequirements input_0_requirements;
  LITERT_ASSERT_OK(LiteRtDispatchGetInputRequirements(
      invocation_context, /*input_index=*/0, &kInput0TensorType,
      &input_0_requirements));

  LiteRtTensorBufferType input_0_type;
  LITERT_ASSERT_OK(LiteRtGetTensorBufferRequirementsSupportedTensorBufferType(
      input_0_requirements, /*type_index=*/0, &input_0_type));

  size_t input_0_size;
  LITERT_ASSERT_OK(LiteRtGetTensorBufferRequirementsBufferSize(
      input_0_requirements, &input_0_size));
  ASSERT_GE(input_0_size, sizeof(kTestInput0Tensor));

  LiteRtTensorBufferRequirements input_1_requirements;
  LITERT_ASSERT_OK(LiteRtDispatchGetInputRequirements(
      invocation_context, /*input_index=*/1, &kInput1TensorType,
      &input_1_requirements));

  LiteRtTensorBufferType input_1_type;
  LITERT_ASSERT_OK(LiteRtGetTensorBufferRequirementsSupportedTensorBufferType(
      input_1_requirements, /*type_index=*/0, &input_1_type));

  size_t input_1_size;
  LITERT_ASSERT_OK(LiteRtGetTensorBufferRequirementsBufferSize(
      input_1_requirements, &input_1_size));
  ASSERT_GE(input_1_size, sizeof(kTestInput1Tensor));

  LiteRtTensorBufferRequirements output_requirements;
  LITERT_ASSERT_OK(LiteRtDispatchGetOutputRequirements(
      invocation_context, /*output_index=*/0, &kOutputTensorType,
      &output_requirements));

  LiteRtTensorBufferType output_type;
  LITERT_ASSERT_OK(LiteRtGetTensorBufferRequirementsSupportedTensorBufferType(
      output_requirements, /*type_index=*/0, &output_type));

  size_t output_size;
  LITERT_ASSERT_OK(LiteRtGetTensorBufferRequirementsBufferSize(
      output_requirements, &output_size));
  ASSERT_GE(output_size, sizeof(kTestOutputTensor));

  LiteRtDestroyTensorBufferRequirements(input_0_requirements);
  LiteRtDestroyTensorBufferRequirements(input_1_requirements);
  LiteRtDestroyTensorBufferRequirements(output_requirements);

  LiteRtTensorBuffer input_0_tensor_buffer;
  LITERT_ASSERT_OK(
      LiteRtCreateManagedTensorBuffer(env(), input_0_type, &kInput0TensorType,
                                      input_0_size, &input_0_tensor_buffer));

  LiteRtTensorBuffer input_1_tensor_buffer;
  LITERT_ASSERT_OK(
      LiteRtCreateManagedTensorBuffer(env(), input_1_type, &kInput1TensorType,
                                      input_1_size, &input_1_tensor_buffer));

  LiteRtTensorBuffer output_tensor_buffer;
  LITERT_ASSERT_OK(
      LiteRtCreateManagedTensorBuffer(env(), output_type, &kOutputTensorType,
                                      output_size, &output_tensor_buffer));

  LiteRtTensorBufferHandle input_1_handle;
  LITERT_ASSERT_OK(LiteRtDispatchRegisterTensorBuffer(
      device_context(), input_1_tensor_buffer, &input_1_handle));

  LiteRtTensorBufferHandle input_0_handle;
  LITERT_ASSERT_OK(LiteRtDispatchRegisterTensorBuffer(
      device_context(), input_0_tensor_buffer, &input_0_handle));

  LiteRtTensorBufferHandle output_handle;
  LITERT_ASSERT_OK(LiteRtDispatchRegisterTensorBuffer(
      device_context(), output_tensor_buffer, &output_handle));

  LITERT_ASSERT_OK(LiteRtDispatchAttachInput(invocation_context,
                                             /*graph_input_index=*/0,
                                             input_0_handle));
  LITERT_ASSERT_OK(LiteRtDispatchAttachInput(invocation_context,
                                             /*graph_input_index=*/1,
                                             input_1_handle));
  LITERT_ASSERT_OK(LiteRtDispatchAttachOutput(invocation_context,
                                              /*graph_output_index=*/0,
                                              output_handle));

  {
    void* host_mem_addr;

    LITERT_ASSERT_OK(LiteRtLockTensorBuffer(input_0_tensor_buffer,
                                            &host_mem_addr,
                                            kLiteRtTensorBufferLockModeWrite));
    std::memcpy(host_mem_addr, kTestInput0Tensor, sizeof(kTestInput0Tensor));
    LITERT_ASSERT_OK(LiteRtUnlockTensorBuffer(input_0_tensor_buffer));

    LITERT_ASSERT_OK(LiteRtLockTensorBuffer(input_1_tensor_buffer,
                                            &host_mem_addr,
                                            kLiteRtTensorBufferLockModeWrite));
    std::memcpy(host_mem_addr, kTestInput1Tensor, sizeof(kTestInput1Tensor));
    LITERT_ASSERT_OK(LiteRtUnlockTensorBuffer(input_1_tensor_buffer));
  }

  std::optional<AttachInputEventsExclusiveState> attach_input_events_state;
  if (attach_input_events) {
    if ((capabilities & kLiteRtDispatchCapabilitiesAsync) == 0) {
      GTEST_SKIP() << "Async API is not supported";
    }

    std::shared_ptr<fence_util::TestKernelFence> input_fence_0 =
        fence_util::CreateFence();
    LiteRtEvent input_event_0;
    LITERT_ASSERT_OK(
        LiteRtCreateEventFromSyncFenceFd(env(), input_fence_0->GetFd(),
                                         /*owns_fd=*/false, &input_event_0));

    std::shared_ptr<fence_util::TestKernelFence> input_fence_1 =
        fence_util::CreateFence();
    LiteRtEvent input_event_1;
    LITERT_ASSERT_OK(
        LiteRtCreateEventFromSyncFenceFd(env(), input_fence_1->GetFd(),
                                         /*owns_fd=*/false, &input_event_1));

    LITERT_ASSERT_OK(LiteRtDispatchAttachInputEvent(
        invocation_context, /*graph_input_index=*/0, input_event_0));
    LITERT_ASSERT_OK(LiteRtDispatchAttachInputEvent(
        invocation_context, /*graph_input_index=*/1, input_event_1));

    thread::DefaultQueue()->Schedule([=] {
      absl::SleepFor(absl::Milliseconds(100));
      ASSERT_OK(input_fence_1->Signal(/*success=*/true));
    });
    thread::DefaultQueue()->Schedule([=] {
      absl::SleepFor(absl::Milliseconds(200));
      ASSERT_OK(input_fence_0->Signal(/*success=*/true));
    });

    attach_input_events_state.emplace(std::move(input_fence_0), input_event_0,
                                      std::move(input_fence_1), input_event_1);
  }

  switch (icontext_invoke_mode) {
    case IContextInvokeMode::kSync:
      LITERT_ASSERT_OK(LiteRtDispatchInvoke(invocation_context));
      break;
    case IContextInvokeMode::kAsync:
      if ((capabilities & kLiteRtDispatchCapabilitiesAsync) == 0) {
        GTEST_SKIP() << "Async API is not supported";
      }

      LiteRtEvent output_event;
      LITERT_ASSERT_OK(LiteRtDispatchInvokeAsync(invocation_context,
                                                 /*num_output_events=*/1,
                                                 &output_event));

      LITERT_ASSERT_OK(
          LiteRtSetTensorBufferEvent(output_tensor_buffer, output_event));
      break;
  }

  {
    void* host_mem_addr;
    LITERT_ASSERT_OK(LiteRtLockTensorBuffer(
        output_tensor_buffer, &host_mem_addr, kLiteRtTensorBufferLockModeRead));

    auto output = absl::MakeConstSpan(static_cast<float*>(host_mem_addr),
                                      kTestOutputSize);
    for (size_t i = 0; i < kTestOutputSize; ++i) {
      LITERT_LOG(LITERT_INFO, "%f\t%f", output[i], kTestOutputTensor[i]);
    }
    EXPECT_THAT(output, Pointwise(testing::FloatNear(1e-3), kTestOutputTensor));

    LITERT_ASSERT_OK(LiteRtUnlockTensorBuffer(output_tensor_buffer));
  }

  if (attach_input_events_state.has_value()) {
    LiteRtDestroyEvent(attach_input_events_state->input_event_0);
    LiteRtDestroyEvent(attach_input_events_state->input_event_1);
  }

  LITERT_ASSERT_OK(LiteRtDispatchDetachInput(
      invocation_context, /*graph_input_index=*/0, input_0_handle));
  LITERT_ASSERT_OK(LiteRtDispatchDetachInput(
      invocation_context, /*graph_input_index=*/1, input_1_handle));
  LITERT_ASSERT_OK(LiteRtDispatchDetachOutput(
      invocation_context, /*graph_output_index=*/0, output_handle));

  LITERT_ASSERT_OK(
      LiteRtDispatchUnregisterTensorBuffer(device_context(), output_handle));
  LITERT_ASSERT_OK(
      LiteRtDispatchUnregisterTensorBuffer(device_context(), input_1_handle));
  LITERT_ASSERT_OK(
      LiteRtDispatchUnregisterTensorBuffer(device_context(), input_0_handle));

  LiteRtDestroyTensorBuffer(output_tensor_buffer);
  LiteRtDestroyTensorBuffer(input_1_tensor_buffer);
  LiteRtDestroyTensorBuffer(input_0_tensor_buffer);

  LITERT_ASSERT_OK(LiteRtDispatchInvocationContextDestroy(invocation_context));

  if (graph_interface_state.has_value()) {
    LITERT_ASSERT_OK(LiteRtDispatchGraphDestroy(graph_interface_state->graph));

    LITERT_ASSERT_OK(LiteRtDispatchUnloadExecutable(
        device_context(), graph_interface_state->exec_handle));
  }
}

TEST_F(SimpleModelTest, ExecutableFileCaching) {
  int fd = open(std::string(model_file_path()).c_str(),
                O_RDONLY);  // NOLINT(misc-include-cleaner)
  ASSERT_GE(fd, 0);

  absl::Cleanup close_fd = [fd] { EXPECT_EQ(close(fd), 0); };
  LiteRtMemBuffer bytecode_buffer = {
      /*.fd=*/fd,
      /*.base_addr=*/nullptr,
      /*.offset=*/0,
      /*.size=*/model_bytecode().size,
  };

  LiteRtDispatchExecutableHandle handle1;
  LITERT_ASSERT_OK(LiteRtDispatchLoadExecutable(
      device_context(), kLiteRtDispatchExecutableTypeMlModel, &bytecode_buffer,
      &handle1));
  LiteRtDispatchExecutableHandle handle2;
  LITERT_ASSERT_OK(LiteRtDispatchLoadExecutable(
      device_context(), kLiteRtDispatchExecutableTypeMlModel, &bytecode_buffer,
      &handle2));

  // Verify caching returns identical executable handle.
  EXPECT_EQ(handle1, handle2);

  LITERT_ASSERT_OK(LiteRtDispatchUnloadExecutable(device_context(), handle1));
  LITERT_ASSERT_OK(LiteRtDispatchUnloadExecutable(device_context(), handle2));
}

TEST_F(SimpleModelTest, OffsetHostMemoryOutOfBoundsFails) {
  // Copies the standard runtime context definition.
  LiteRtRuntimeContext mocked_context = *LrtGetRuntimeContext();

  // We mock `get_tensor_buffer_offset` because LiteRtCreateManagedTensorBuffer
  // does not support specifying an offset, and hardware handle buffer
  // types (AHWB/DMA-BUF) are problematic on sandboxed test servers.
  mocked_context.get_tensor_buffer_offset = [](LiteRtTensorBuffer,
                                               size_t* offset) -> LiteRtStatus {
    *offset = 128;
    return kLiteRtStatusOk;
  };

  // Creates a custom DeviceContext using the mocked runtime context.
  LiteRtOptions options;
  LITERT_ASSERT_OK(LiteRtCreateOptions(&options));

  LiteRtDispatchDeviceContext custom_context;
  LITERT_ASSERT_OK(LiteRtDispatchDeviceContextCreate(&mocked_context, options,
                                                     &custom_context));
  LiteRtDestroyOptions(options);

  LiteRtDispatchInvocationContext invocation_context;
  LITERT_ASSERT_OK(LiteRtDispatchInvocationContextCreate(
      &mocked_context, custom_context, kLiteRtDispatchExecutableTypeMlModel,
      &model_bytecode(),
      /*function_name=*/nullptr,
      /*num_inputs=*/2, /*num_outputs=*/1, &invocation_context));

  // Gathers output buffer requirements.
  LiteRtTensorBufferRequirements output_requirements;
  LITERT_ASSERT_OK(LiteRtDispatchGetOutputRequirements(
      invocation_context, /*output_index=*/0, &kOutputTensorType,
      &output_requirements));

  LiteRtTensorBufferType output_type;
  LITERT_ASSERT_OK(LiteRtGetTensorBufferRequirementsSupportedTensorBufferType(
      output_requirements, /*type_index=*/0, &output_type));

  size_t output_size;
  LITERT_ASSERT_OK(LiteRtGetTensorBufferRequirementsBufferSize(
      output_requirements, &output_size));

  LiteRtDestroyTensorBufferRequirements(output_requirements);

  // The required output_size is 8 bytes, but we allocate a 64-byte buffer
  // to perform the offset out-of-bounds test.
  LiteRtRankedTensorType tensor_type = {
      .element_type = kLiteRtElementTypeFloat32,
      .layout =
          {
              .rank = 1,
              .has_strides = false,
              .dimensions = {16},  // 16 * 4 bytes = 64 bytes
          },
  };
  LiteRtTensorBuffer tensor_buffer;
  const size_t kBufferAllocSize = 64;
  LITERT_ASSERT_OK(LiteRtCreateManagedTensorBuffer(
      env(), output_type, &tensor_type, kBufferAllocSize, &tensor_buffer));

  size_t registered_size;
  LITERT_ASSERT_OK(LiteRtGetTensorBufferSize(tensor_buffer, &registered_size));
  ASSERT_EQ(registered_size, kBufferAllocSize);

  LiteRtTensorBufferHandle handle;
  // This must fail because offset (128) > size (64).
  EXPECT_EQ(LiteRtDispatchRegisterTensorBuffer(custom_context, tensor_buffer,
                                               &handle),
            kLiteRtStatusErrorInvalidArgument);

  LiteRtDestroyTensorBuffer(tensor_buffer);
  LITERT_ASSERT_OK(LiteRtDispatchInvocationContextDestroy(invocation_context));
  LiteRtDispatchDeviceContextDestroy(custom_context);
}

TEST_F(SimpleModelTest, TwoNodeGraph) {
  // Builds and invokes the following graph:
  //
  // Graph Inputs
  //  [0]      [1]      [2]
  //   │        │        │
  //   │(E0)    │(E1)    │(E2)
  //   │    ┌───┴───┐    │
  //  ┌▽────▽┐     ┌▽────▽┐
  //  │Node 0│     │Node 1│
  //  └┬─────┘     └┬─────┘
  //   │(E3)        │(E4)
  //   ▽            ▽
  //  [0]          [1]
  // Graph Outputs

  int capabilities;
  LITERT_ASSERT_OK(LiteRtDispatchGetCapabilities(&capabilities));
  // This test exercises the graph API.
  ASSERT_NE(capabilities & kLiteRtDispatchCapabilitiesGraph, 0);

  LiteRtDispatchExecutableHandle exec_handle;
  LITERT_ASSERT_OK(LiteRtDispatchLoadExecutable(
      device_context(), kLiteRtDispatchExecutableTypeMlModel, &model_bytecode(),
      &exec_handle));

  LiteRtDispatchGraph graph;
  LITERT_ASSERT_OK(LiteRtDispatchGraphCreate(device_context(), &graph));

  LITERT_ASSERT_OK(
      LiteRtDispatchAddNode(graph, /*node_id=*/0, kLiteRtDispatchNodeTypeNpu));
  LITERT_ASSERT_OK(
      LiteRtDispatchAddNode(graph, /*node_id=*/1, kLiteRtDispatchNodeTypeNpu));

  LITERT_ASSERT_OK(LiteRtDispatchAddEdge(graph, /*edge_id=*/0));
  LITERT_ASSERT_OK(LiteRtDispatchAddEdge(graph, /*edge_id=*/1));
  LITERT_ASSERT_OK(LiteRtDispatchAddEdge(graph, /*edge_id=*/2));
  LITERT_ASSERT_OK(LiteRtDispatchAddEdge(graph, /*edge_id=*/3));
  LITERT_ASSERT_OK(LiteRtDispatchAddEdge(graph, /*edge_id=*/4));

  LITERT_ASSERT_OK(LiteRtDispatchAssignNodeFunction(
      graph, /*node_id=*/0, exec_handle, /*function_name=*/nullptr));
  LITERT_ASSERT_OK(LiteRtDispatchAssignNodeFunction(
      graph, /*node_id=*/1, exec_handle, /*function_name=*/nullptr));

  // Connects Node 0 inputs.
  LITERT_ASSERT_OK(LiteRtDispatchConnectNodeInput(
      graph, /*node_id=*/0, /*input_index=*/0, /*edge_id=*/0));
  LITERT_ASSERT_OK(LiteRtDispatchConnectNodeInput(
      graph, /*node_id=*/0, /*input_index=*/1, /*edge_id=*/1));

  // Connects Node 1 inputs.
  LITERT_ASSERT_OK(LiteRtDispatchConnectNodeInput(
      graph, /*node_id=*/1, /*input_index=*/0, /*edge_id=*/1));
  LITERT_ASSERT_OK(LiteRtDispatchConnectNodeInput(
      graph, /*node_id=*/1, /*input_index=*/1, /*edge_id=*/2));

  // Connect Node outputs. Each node has a single output.
  LITERT_ASSERT_OK(LiteRtDispatchConnectNodeOutput(
      graph, /*node_id=*/0, /*output_index=*/0, /*edge_id=*/3));
  LITERT_ASSERT_OK(LiteRtDispatchConnectNodeOutput(
      graph, /*node_id=*/1, /*output_index=*/0, /*edge_id=*/4));

  // Connect Graph inputs
  LITERT_ASSERT_OK(LiteRtDispatchConnectGraphInput(graph, /*input_index=*/0,
                                                   /*edge_id=*/0));
  LITERT_ASSERT_OK(LiteRtDispatchConnectGraphInput(graph, /*input_index=*/1,
                                                   /*edge_id=*/1));
  LITERT_ASSERT_OK(LiteRtDispatchConnectGraphInput(graph, /*input_index=*/2,
                                                   /*edge_id=*/2));

  // Connect Graph outputs
  LITERT_ASSERT_OK(LiteRtDispatchConnectGraphOutput(graph, /*output_index=*/0,
                                                    /*edge_id=*/3));
  LITERT_ASSERT_OK(LiteRtDispatchConnectGraphOutput(graph, /*output_index=*/1,
                                                    /*edge_id=*/4));

  // Prepares for invocation.
  LiteRtDispatchInvocationContext invocation_context;
  LITERT_ASSERT_OK(LiteRtDispatchInvocationContextCreateFromGraph(
      device_context(), graph, &invocation_context));

  LiteRtTensorBufferRequirements input_reqs[3];
  LiteRtTensorBufferRequirements output_reqs[2];

  for (int i = 0; i < 3; ++i) {
    LITERT_ASSERT_OK(LiteRtDispatchGetInputRequirements(
        invocation_context, i, &kInput0TensorType, &input_reqs[i]));
  }
  for (int i = 0; i < 2; ++i) {
    LITERT_ASSERT_OK(LiteRtDispatchGetOutputRequirements(
        invocation_context, i, &kOutputTensorType, &output_reqs[i]));
  }

  LiteRtTensorBufferType input_types[3];
  size_t input_sizes[3];
  LiteRtTensorBuffer input_buffers[3];
  LiteRtTensorBufferHandle input_handles[3];

  for (int i = 0; i < 3; ++i) {
    LITERT_ASSERT_OK(LiteRtGetTensorBufferRequirementsSupportedTensorBufferType(
        input_reqs[i], 0, &input_types[i]));
    LITERT_ASSERT_OK(LiteRtGetTensorBufferRequirementsBufferSize(
        input_reqs[i], &input_sizes[i]));
    LITERT_ASSERT_OK(LiteRtCreateManagedTensorBuffer(
        env(), input_types[i], &kInput0TensorType, input_sizes[i],
        &input_buffers[i]));
    LITERT_ASSERT_OK(LiteRtDispatchRegisterTensorBuffer(
        device_context(), input_buffers[i], &input_handles[i]));
    LITERT_ASSERT_OK(
        LiteRtDispatchAttachInput(invocation_context, i, input_handles[i]));
    LiteRtDestroyTensorBufferRequirements(input_reqs[i]);
  }

  LiteRtTensorBufferType output_types[2];
  size_t output_sizes[2];
  LiteRtTensorBuffer output_buffers[2];
  LiteRtTensorBufferHandle output_handles[2];

  for (int i = 0; i < 2; ++i) {
    LITERT_ASSERT_OK(LiteRtGetTensorBufferRequirementsSupportedTensorBufferType(
        output_reqs[i], 0, &output_types[i]));
    LITERT_ASSERT_OK(LiteRtGetTensorBufferRequirementsBufferSize(
        output_reqs[i], &output_sizes[i]));
    LITERT_ASSERT_OK(LiteRtCreateManagedTensorBuffer(
        env(), output_types[i], &kOutputTensorType, output_sizes[i],
        &output_buffers[i]));
    LITERT_ASSERT_OK(LiteRtDispatchRegisterTensorBuffer(
        device_context(), output_buffers[i], &output_handles[i]));
    LITERT_ASSERT_OK(
        LiteRtDispatchAttachOutput(invocation_context, i, output_handles[i]));
    LiteRtDestroyTensorBufferRequirements(output_reqs[i]);
  }

  const float kTestInput2Tensor[] = {100.0f, 200.0f};
  {
    void* host_mem_addr;
    LITERT_ASSERT_OK(LiteRtLockTensorBuffer(input_buffers[0], &host_mem_addr,
                                            kLiteRtTensorBufferLockModeWrite));
    std::memcpy(host_mem_addr, kTestInput0Tensor, sizeof(kTestInput0Tensor));
    LITERT_ASSERT_OK(LiteRtUnlockTensorBuffer(input_buffers[0]));

    LITERT_ASSERT_OK(LiteRtLockTensorBuffer(input_buffers[1], &host_mem_addr,
                                            kLiteRtTensorBufferLockModeWrite));
    std::memcpy(host_mem_addr, kTestInput1Tensor, sizeof(kTestInput1Tensor));
    LITERT_ASSERT_OK(LiteRtUnlockTensorBuffer(input_buffers[1]));

    LITERT_ASSERT_OK(LiteRtLockTensorBuffer(input_buffers[2], &host_mem_addr,
                                            kLiteRtTensorBufferLockModeWrite));
    std::memcpy(host_mem_addr, kTestInput2Tensor, sizeof(kTestInput2Tensor));
    LITERT_ASSERT_OK(LiteRtUnlockTensorBuffer(input_buffers[2]));
  }

  // Executes the graph.
  LITERT_ASSERT_OK(LiteRtDispatchInvoke(invocation_context));

  // Checks the results. The program on each node performs an element-wise
  // addition of its two inputs. Each input is a 2-element float vector.

  // output_0 = {1, 2} + {10, 20}
  const float expected_output_0[] = {11.0f, 22.0f};
  // output_1 = {10, 20} + {100, 200}
  const float expected_output_1[] = {110.0f, 220.0f};

  {
    void* host_mem_addr;
    LITERT_ASSERT_OK(LiteRtLockTensorBuffer(output_buffers[0], &host_mem_addr,
                                            kLiteRtTensorBufferLockModeRead));
    auto output_0 = absl::MakeConstSpan(static_cast<float*>(host_mem_addr),
                                        kTestOutputSize);
    EXPECT_THAT(output_0,
                Pointwise(testing::FloatNear(1e-3), expected_output_0));
    LITERT_ASSERT_OK(LiteRtUnlockTensorBuffer(output_buffers[0]));

    LITERT_ASSERT_OK(LiteRtLockTensorBuffer(output_buffers[1], &host_mem_addr,
                                            kLiteRtTensorBufferLockModeRead));
    auto output_1 = absl::MakeConstSpan(static_cast<float*>(host_mem_addr),
                                        kTestOutputSize);
    EXPECT_THAT(output_1,
                Pointwise(testing::FloatNear(1e-3), expected_output_1));
    LITERT_ASSERT_OK(LiteRtUnlockTensorBuffer(output_buffers[1]));
  }

  // Cleans up graph resources to avoid memory leaks.
  for (int i = 0; i < 3; ++i) {
    LITERT_ASSERT_OK(
        LiteRtDispatchDetachInput(invocation_context, i, input_handles[i]));
    LITERT_ASSERT_OK(LiteRtDispatchUnregisterTensorBuffer(device_context(),
                                                          input_handles[i]));
    LiteRtDestroyTensorBuffer(input_buffers[i]);
  }
  for (int i = 0; i < 2; ++i) {
    LITERT_ASSERT_OK(
        LiteRtDispatchDetachOutput(invocation_context, i, output_handles[i]));
    LITERT_ASSERT_OK(LiteRtDispatchUnregisterTensorBuffer(device_context(),
                                                          output_handles[i]));
    LiteRtDestroyTensorBuffer(output_buffers[i]);
  }

  LITERT_ASSERT_OK(LiteRtDispatchInvocationContextDestroy(invocation_context));
  LITERT_ASSERT_OK(LiteRtDispatchGraphDestroy(graph));
  LITERT_ASSERT_OK(
      LiteRtDispatchUnloadExecutable(device_context(), exec_handle));
}

TEST_F(SimpleModelTest, DuplicateGraphInputOutputConnectionFails) {
  int capabilities;
  LITERT_ASSERT_OK(LiteRtDispatchGetCapabilities(&capabilities));
  if ((capabilities & kLiteRtDispatchCapabilitiesGraph) == 0) {
    GTEST_SKIP() << "Graph API is not supported";
  }

  LiteRtDispatchGraph graph;
  LITERT_ASSERT_OK(LiteRtDispatchGraphCreate(device_context(), &graph));

  LITERT_ASSERT_OK(LiteRtDispatchAddEdge(graph, /*edge_id=*/0));
  LITERT_ASSERT_OK(LiteRtDispatchAddEdge(graph, /*edge_id=*/1));

  // Connects the same input index 0 twice.
  LITERT_ASSERT_OK(LiteRtDispatchConnectGraphInput(graph, /*input_index=*/0,
                                                   /*edge_id=*/0));
  EXPECT_EQ(LiteRtDispatchConnectGraphInput(graph, /*input_index=*/0,
                                            /*edge_id=*/0),
            kLiteRtStatusErrorInvalidArgument);

  // Connects the same output index 0 twice.
  LITERT_ASSERT_OK(LiteRtDispatchConnectGraphOutput(graph, /*output_index=*/0,
                                                    /*edge_id=*/1));
  EXPECT_EQ(LiteRtDispatchConnectGraphOutput(graph, /*output_index=*/0,
                                             /*edge_id=*/1),
            kLiteRtStatusErrorInvalidArgument);

  LITERT_ASSERT_OK(LiteRtDispatchGraphDestroy(graph));
}

namespace {

class TestVendorPreferredCustomEvent : public LiteRtCustomEventT {
 public:
  explicit TestVendorPreferredCustomEvent(int fd)
      : LiteRtCustomEventT{.Retain = RetainImpl,
                           .Release = ReleaseImpl,
                           .Wait = WaitImpl,
                           .IsSignaled = IsSignaledImpl,
                           .GetNative = GetNativeImpl},
        fd_(fd) {}

 private:
  static void RetainImpl(LiteRtCustomEvent event) {
    static_cast<TestVendorPreferredCustomEvent*>(event)->ref_count_.fetch_add(
        1, std::memory_order_relaxed);
  }

  static void ReleaseImpl(LiteRtCustomEvent event) {
    auto* self = static_cast<TestVendorPreferredCustomEvent*>(event);
    if (self->ref_count_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
      delete self;
    }
  }

  static void WaitImpl(LiteRtCustomEvent, int64_t) {}

  static int IsSignaledImpl(LiteRtCustomEvent) { return 0; }

  static void* GetNativeImpl(LiteRtCustomEvent event) {
    auto* self = static_cast<TestVendorPreferredCustomEvent*>(event);
    return &self->fd_;
  }

  std::atomic<int> ref_count_{1};
  int fd_ = -1;
};

}  // namespace

TEST_F(SimpleModelTest, VendorPreferredCustomOutputEventEndToEnd) {
  int capabilities;
  LITERT_ASSERT_OK(LiteRtDispatchGetCapabilities(&capabilities));
  if ((capabilities & kLiteRtDispatchCapabilitiesAsync) == 0) {
    GTEST_SKIP() << "Async API is not supported";
  }

  // Enable vendor-preferred fence via privileged device context options.
  LrtGoogleTensorPrivilegedOptions gt_options = nullptr;
  LITERT_ASSERT_OK(LrtCreateGoogleTensorPrivilegedOptions(&gt_options));
  LITERT_ASSERT_OK(
      LrtSetGoogleTensorPrivilegedUseVendorPreferredFence(gt_options, true));
  const char* identifier = nullptr;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  LITERT_ASSERT_OK(LrtGetOpaqueGoogleTensorPrivilegedOptionsData(
      gt_options, &identifier, &payload, &payload_deleter));
  LrtDestroyGoogleTensorPrivilegedOptions(gt_options);

  LiteRtOpaqueOptions opaque_options = nullptr;
  LITERT_ASSERT_OK(LiteRtCreateOpaqueOptions(identifier, payload,
                                             payload_deleter, &opaque_options));
  LiteRtOptions options = nullptr;
  LITERT_ASSERT_OK(LiteRtCreateOptions(&options));
  LITERT_ASSERT_OK(LiteRtAddOpaqueOptions(options, opaque_options));

  LiteRtDispatchDeviceContext custom_device_context = nullptr;
  LITERT_ASSERT_OK(LiteRtDispatchDeviceContextCreate(
      LrtGetRuntimeContext(), options, &custom_device_context));
  LiteRtDestroyOptions(options);

  LiteRtDispatchInvocationContext invocation_context;
  LITERT_ASSERT_OK(LiteRtDispatchInvocationContextCreate(
      LrtGetRuntimeContext(), custom_device_context,
      kLiteRtDispatchExecutableTypeMlModel, &model_bytecode(),
      /*function_name=*/nullptr,
      /*num_inputs=*/2, /*num_outputs=*/1, &invocation_context));

  LiteRtTensorBufferRequirements input_0_requirements;
  LITERT_ASSERT_OK(LiteRtDispatchGetInputRequirements(
      invocation_context, /*input_index=*/0, &kInput0TensorType,
      &input_0_requirements));
  LiteRtTensorBufferType input_0_type;
  LITERT_ASSERT_OK(LiteRtGetTensorBufferRequirementsSupportedTensorBufferType(
      input_0_requirements, /*type_index=*/0, &input_0_type));
  size_t input_0_size;
  LITERT_ASSERT_OK(LiteRtGetTensorBufferRequirementsBufferSize(
      input_0_requirements, &input_0_size));
  LiteRtDestroyTensorBufferRequirements(input_0_requirements);

  LiteRtTensorBufferRequirements input_1_requirements;
  LITERT_ASSERT_OK(LiteRtDispatchGetInputRequirements(
      invocation_context, /*input_index=*/1, &kInput1TensorType,
      &input_1_requirements));
  LiteRtTensorBufferType input_1_type;
  LITERT_ASSERT_OK(LiteRtGetTensorBufferRequirementsSupportedTensorBufferType(
      input_1_requirements, /*type_index=*/0, &input_1_type));
  size_t input_1_size;
  LITERT_ASSERT_OK(LiteRtGetTensorBufferRequirementsBufferSize(
      input_1_requirements, &input_1_size));
  LiteRtDestroyTensorBufferRequirements(input_1_requirements);

  LiteRtTensorBufferRequirements output_requirements;
  LITERT_ASSERT_OK(LiteRtDispatchGetOutputRequirements(
      invocation_context, /*output_index=*/0, &kOutputTensorType,
      &output_requirements));
  LiteRtTensorBufferType output_type;
  LITERT_ASSERT_OK(LiteRtGetTensorBufferRequirementsSupportedTensorBufferType(
      output_requirements, /*type_index=*/0, &output_type));
  size_t output_size;
  LITERT_ASSERT_OK(LiteRtGetTensorBufferRequirementsBufferSize(
      output_requirements, &output_size));
  LiteRtDestroyTensorBufferRequirements(output_requirements);

  LiteRtTensorBuffer input_0_tensor_buffer;
  LITERT_ASSERT_OK(
      LiteRtCreateManagedTensorBuffer(env(), input_0_type, &kInput0TensorType,
                                      input_0_size, &input_0_tensor_buffer));
  LiteRtTensorBuffer input_1_tensor_buffer;
  LITERT_ASSERT_OK(
      LiteRtCreateManagedTensorBuffer(env(), input_1_type, &kInput1TensorType,
                                      input_1_size, &input_1_tensor_buffer));
  LiteRtTensorBuffer output_tensor_buffer;
  LITERT_ASSERT_OK(
      LiteRtCreateManagedTensorBuffer(env(), output_type, &kOutputTensorType,
                                      output_size, &output_tensor_buffer));

  LiteRtTensorBufferHandle input_0_handle;
  LITERT_ASSERT_OK(LiteRtDispatchRegisterTensorBuffer(
      custom_device_context, input_0_tensor_buffer, &input_0_handle));
  LiteRtTensorBufferHandle input_1_handle;
  LITERT_ASSERT_OK(LiteRtDispatchRegisterTensorBuffer(
      custom_device_context, input_1_tensor_buffer, &input_1_handle));
  LiteRtTensorBufferHandle output_handle;
  LITERT_ASSERT_OK(LiteRtDispatchRegisterTensorBuffer(
      custom_device_context, output_tensor_buffer, &output_handle));

  LITERT_ASSERT_OK(LiteRtDispatchAttachInput(
      invocation_context, /*graph_input_index=*/0, input_0_handle));
  LITERT_ASSERT_OK(LiteRtDispatchAttachInput(
      invocation_context, /*graph_input_index=*/1, input_1_handle));
  LITERT_ASSERT_OK(LiteRtDispatchAttachOutput(
      invocation_context, /*graph_output_index=*/0, output_handle));

  {
    void* host_mem_addr;
    LITERT_ASSERT_OK(LiteRtLockTensorBuffer(input_0_tensor_buffer,
                                            &host_mem_addr,
                                            kLiteRtTensorBufferLockModeWrite));
    std::memcpy(host_mem_addr, kTestInput0Tensor, sizeof(kTestInput0Tensor));
    LITERT_ASSERT_OK(LiteRtUnlockTensorBuffer(input_0_tensor_buffer));

    LITERT_ASSERT_OK(LiteRtLockTensorBuffer(input_1_tensor_buffer,
                                            &host_mem_addr,
                                            kLiteRtTensorBufferLockModeWrite));
    std::memcpy(host_mem_addr, kTestInput1Tensor, sizeof(kTestInput1Tensor));
    LITERT_ASSERT_OK(LiteRtUnlockTensorBuffer(input_1_tensor_buffer));
  }

  LiteRtEvent output_event = nullptr;
  LITERT_ASSERT_OK(LiteRtDispatchInvokeAsync(
      invocation_context, /*num_output_events=*/1, &output_event));
  ASSERT_NE(output_event, nullptr);

  LiteRtEventType output_event_type = LiteRtEventTypeUnknown;
  LITERT_ASSERT_OK(LiteRtGetEventEventType(output_event, &output_event_type));
#if defined(__ANDROID__)
  // On devices where vendor-preferred (IIF) fences are not supported (e.g.
  // pre-Laguna or when `enable_iif_for_priv_app` is disabled), `InvokeAsync`
  // falls back to DMA fences and returns a `LiteRtEventTypeSyncFenceFd` event.
  ASSERT_THAT(output_event_type, testing::AnyOf(LiteRtEventTypeCustom,
                                                LiteRtEventTypeSyncFenceFd));
#else
  ASSERT_EQ(output_event_type, LiteRtEventTypeCustom);
#endif

  if (output_event_type == LiteRtEventTypeCustom) {
    LiteRtCustomEvent custom_output_event = nullptr;
    LITERT_ASSERT_OK(LiteRtGetCustomEvent(output_event, &custom_output_event));
    ASSERT_NE(custom_output_event, nullptr);
    ASSERT_NE(custom_output_event->GetNative, nullptr);
    void* native_fd_ptr = custom_output_event->GetNative(custom_output_event);
    ASSERT_NE(native_fd_ptr, nullptr);
    EXPECT_GE(*static_cast<const int*>(native_fd_ptr), 0);
  } else {
    int sync_fence_fd = -1;
    LITERT_ASSERT_OK(LiteRtGetEventSyncFenceFd(output_event, &sync_fence_fd));
    EXPECT_GE(sync_fence_fd, 0);
  }

  // Chain `output_event` as an input event to a second async invocation to
  // exercise `AttachInputEvent` with the returned output event end-to-end.
  LITERT_ASSERT_OK(LiteRtDispatchAttachInputEvent(
      invocation_context, /*graph_input_index=*/0, output_event));

  LiteRtEvent second_output_event = nullptr;
  LITERT_ASSERT_OK(LiteRtDispatchInvokeAsync(
      invocation_context, /*num_output_events=*/1, &second_output_event));
  ASSERT_NE(second_output_event, nullptr);
  LiteRtDestroyEvent(output_event);

  LiteRtEventType second_output_event_type = LiteRtEventTypeUnknown;
  LITERT_ASSERT_OK(
      LiteRtGetEventEventType(second_output_event, &second_output_event_type));
  EXPECT_EQ(second_output_event_type, output_event_type);

  LiteRtCustomEvent second_custom_output_event = nullptr;
  if (second_output_event_type == LiteRtEventTypeCustom) {
    LITERT_ASSERT_OK(
        LiteRtGetCustomEvent(second_output_event, &second_custom_output_event));
    ASSERT_NE(second_custom_output_event, nullptr);
    ASSERT_NE(second_custom_output_event->IsSignaled, nullptr);
  }

  LITERT_ASSERT_OK(
      LiteRtSetTensorBufferEvent(output_tensor_buffer, second_output_event));

  {
    void* host_mem_addr;
    LITERT_ASSERT_OK(LiteRtLockTensorBuffer(
        output_tensor_buffer, &host_mem_addr, kLiteRtTensorBufferLockModeRead));
    if (second_custom_output_event != nullptr) {
      EXPECT_EQ(
          second_custom_output_event->IsSignaled(second_custom_output_event),
          1);
    }
    auto output = absl::MakeConstSpan(static_cast<float*>(host_mem_addr),
                                      kTestOutputSize);
    EXPECT_THAT(output, Pointwise(testing::FloatNear(1e-3), kTestOutputTensor));
    LITERT_ASSERT_OK(LiteRtUnlockTensorBuffer(output_tensor_buffer));
  }

  LITERT_ASSERT_OK(LiteRtDispatchDetachInput(
      invocation_context, /*graph_input_index=*/0, input_0_handle));
  LITERT_ASSERT_OK(LiteRtDispatchDetachInput(
      invocation_context, /*graph_input_index=*/1, input_1_handle));
  LITERT_ASSERT_OK(LiteRtDispatchDetachOutput(
      invocation_context, /*graph_output_index=*/0, output_handle));

  LITERT_ASSERT_OK(LiteRtDispatchUnregisterTensorBuffer(custom_device_context,
                                                        output_handle));
  LITERT_ASSERT_OK(LiteRtDispatchUnregisterTensorBuffer(custom_device_context,
                                                        input_1_handle));
  LITERT_ASSERT_OK(LiteRtDispatchUnregisterTensorBuffer(custom_device_context,
                                                        input_0_handle));

  LiteRtDestroyTensorBuffer(output_tensor_buffer);
  LiteRtDestroyTensorBuffer(input_1_tensor_buffer);
  LiteRtDestroyTensorBuffer(input_0_tensor_buffer);

  LITERT_ASSERT_OK(LiteRtDispatchInvocationContextDestroy(invocation_context));
  LITERT_ASSERT_OK(LiteRtDispatchDeviceContextDestroy(custom_device_context));
}

TEST_F(SimpleModelTest, AttachCustomInputEvent) {
  int capabilities;
  LITERT_ASSERT_OK(LiteRtDispatchGetCapabilities(&capabilities));
  if ((capabilities & kLiteRtDispatchCapabilitiesAsync) == 0) {
    GTEST_SKIP() << "Async API is not supported";
  }

  LiteRtDispatchInvocationContext invocation_context;
  LITERT_ASSERT_OK(LiteRtDispatchInvocationContextCreate(
      LrtGetRuntimeContext(), device_context(),
      kLiteRtDispatchExecutableTypeMlModel, &model_bytecode(),
      /*function_name=*/nullptr,
      /*num_inputs=*/2, /*num_outputs=*/1, &invocation_context));

  std::shared_ptr<fence_util::TestKernelFence> input_fence =
      fence_util::CreateFence();
  LiteRtEvent valid_input_event = nullptr;
  LITERT_ASSERT_OK(LiteRtCreateManagedEvent(env(), LiteRtEventTypeCustom,
                                            &valid_input_event));
  auto* custom_in = new TestVendorPreferredCustomEvent(input_fence->GetFd());
  LITERT_ASSERT_OK(LiteRtSetCustomEvent(valid_input_event, custom_in));
  custom_in->Release(custom_in);

  LITERT_ASSERT_OK(LiteRtDispatchAttachInputEvent(
      invocation_context, /*graph_input_index=*/0, valid_input_event));

  // Attaching a custom event with an invalid (< 0) fd must fail.
  LiteRtEvent invalid_fd_event = nullptr;
  LITERT_ASSERT_OK(LiteRtCreateManagedEvent(env(), LiteRtEventTypeCustom,
                                            &invalid_fd_event));
  auto* invalid_custom_in = new TestVendorPreferredCustomEvent(/*fd=*/-1);
  LITERT_ASSERT_OK(LiteRtSetCustomEvent(invalid_fd_event, invalid_custom_in));
  invalid_custom_in->Release(invalid_custom_in);

  EXPECT_EQ(LiteRtDispatchAttachInputEvent(
                invocation_context, /*graph_input_index=*/1, invalid_fd_event),
            kLiteRtStatusErrorInvalidArgument);

  LiteRtDestroyEvent(invalid_fd_event);
  LiteRtDestroyEvent(valid_input_event);

  LITERT_ASSERT_OK(LiteRtDispatchInvocationContextDestroy(invocation_context));
}

TEST_F(SimpleModelTest, VeryLargeFirmwareMemoryDeviceContextCreate) {
  LrtGoogleTensorPrivilegedOptions gt_options = nullptr;
  LITERT_ASSERT_OK(LrtCreateGoogleTensorPrivilegedOptions(&gt_options));
  LITERT_ASSERT_OK(
      LrtSetGoogleTensorPrivilegedVeryLargeFirmwareMemory(gt_options, true));
  const char* identifier = nullptr;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  LITERT_ASSERT_OK(LrtGetOpaqueGoogleTensorPrivilegedOptionsData(
      gt_options, &identifier, &payload, &payload_deleter));
  LrtDestroyGoogleTensorPrivilegedOptions(gt_options);

  LiteRtOpaqueOptions opaque_options = nullptr;
  LITERT_ASSERT_OK(LiteRtCreateOpaqueOptions(identifier, payload,
                                             payload_deleter, &opaque_options));
  LiteRtOptions options = nullptr;
  LITERT_ASSERT_OK(LiteRtCreateOptions(&options));
  LITERT_ASSERT_OK(LiteRtAddOpaqueOptions(options, opaque_options));

  LiteRtDispatchDeviceContext custom_device_context = nullptr;
  LITERT_ASSERT_OK(LiteRtDispatchDeviceContextCreate(
      LrtGetRuntimeContext(), options, &custom_device_context));
  LiteRtDestroyOptions(options);

  LITERT_ASSERT_OK(LiteRtDispatchDeviceContextDestroy(custom_device_context));
}

INSTANTIATE_TEST_SUITE_P(AllInterfaces, SimpleModelEndToEndTest,
                         Combine(Values(IContextCreateMode::kInterface,
                                        IContextCreateMode::kGraphInterface),
                                 /*attach_input_events=*/testing::Bool(),
                                 Values(IContextInvokeMode::kSync,
                                        IContextInvokeMode::kAsync)),
                         SimpleModelEndToEndTestParamsToStr);
