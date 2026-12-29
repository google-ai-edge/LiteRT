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

// A dispatch library for the weight streaming tests of the compiled model. It
// accepts whatever the test compiler plugin compiled, computes nothing, and
// tells the test what options its device context is created with
// (weight_streaming_test_observer.h).

#include <cstddef>
#include <cstdint>
#include <vector>

#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/internal/litert_scheduling_info.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_ranked_tensor_type.h"
#include "litert/runtime/testing/weight_streaming_test_observer.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/c/litert_dispatch_api.h"

struct LiteRtDispatchDeviceContextT {
  // The tensor buffers that were registered; a handle is an index plus one.
  std::vector<LiteRtTensorBuffer> buffers;
};

struct LiteRtDispatchInvocationContextT {
  const LiteRtRuntimeContext* runtime_context = nullptr;
};

namespace {

LiteRtStatus Initialize(const LiteRtRuntimeContext* runtime_context,
                        LiteRtEnvironment environment, LiteRtOptions options) {
  return kLiteRtStatusOk;
}

LiteRtStatus GetVendorId(const char** vendor_id) {
  *vendor_id = "WeightStreamingTest";
  return kLiteRtStatusOk;
}

LiteRtStatus GetBuildId(const char** build_id) {
  *build_id = "WeightStreamingTestBuild";
  return kLiteRtStatusOk;
}

LiteRtStatus GetCapabilities(int* capabilities) {
  *capabilities = kLiteRtDispatchCapabilitiesBasic;
  return kLiteRtStatusOk;
}

// What the tests are after: the options that a device context is created
// with are those of the model being created.
LiteRtStatus DeviceContextCreate(const LiteRtRuntimeContext* runtime_context,
                                 LiteRtOptions options,
                                 LiteRtDispatchDeviceContext* device_context) {
  LiteRtOpaqueOptions opaque_options = nullptr;
  void* payload = nullptr;
  if (options != nullptr &&
      runtime_context->get_opaque_options(options, &opaque_options) ==
          kLiteRtStatusOk &&
      opaque_options != nullptr &&
      runtime_context->find_opaque_options_data(
          opaque_options, LITERT_WEIGHT_STREAMING_TEST_OBSERVER_ID, &payload) ==
          kLiteRtStatusOk) {
    const auto* observer =
        static_cast<const LiteRtWeightStreamingTestObserver*>(payload);
    if (observer->on_device_context_create != nullptr) {
      observer->on_device_context_create(observer->user_data, options);
    }
  }
  *device_context = new LiteRtDispatchDeviceContextT();
  return kLiteRtStatusOk;
}

LiteRtStatus DeviceContextDestroy(LiteRtDispatchDeviceContext device_context) {
  delete device_context;
  return kLiteRtStatusOk;
}

LiteRtStatus DeviceContextSetExpectedFunctions(
    LiteRtDispatchDeviceContext device_context,
    const char* const* function_names, int num_function_names) {
  return kLiteRtStatusOk;
}

// Host memory of the size of the tensor.
LiteRtStatus GetRequirements(
    LiteRtDispatchInvocationContext invocation_context,
    const LiteRtRankedTensorType* tensor_type,
    LiteRtTensorBufferRequirements* tensor_buffer_requirements) {
  litert::RankedTensorType type(*tensor_type);
  LITERT_ASSIGN_OR_RETURN(const size_t size, type.Bytes());
  const LiteRtTensorBufferType buffer_type = kLiteRtTensorBufferTypeHostMemory;
  return invocation_context->runtime_context->create_tensor_buffer_requirements(
      1, &buffer_type, size, 0, nullptr, tensor_buffer_requirements);
}

LiteRtStatus GetInputRequirements(
    LiteRtDispatchInvocationContext invocation_context, int input_index,
    const LiteRtRankedTensorType* tensor_type,
    LiteRtTensorBufferRequirements* tensor_buffer_requirements) {
  return GetRequirements(invocation_context, tensor_type,
                         tensor_buffer_requirements);
}

LiteRtStatus GetOutputRequirements(
    LiteRtDispatchInvocationContext invocation_context, int output_index,
    const LiteRtRankedTensorType* tensor_type,
    LiteRtTensorBufferRequirements* tensor_buffer_requirements) {
  return GetRequirements(invocation_context, tensor_type,
                         tensor_buffer_requirements);
}

LiteRtStatus RegisterTensorBuffer(
    LiteRtDispatchDeviceContext device_context,
    LiteRtTensorBuffer tensor_buffer,
    LiteRtTensorBufferHandle* tensor_buffer_handle) {
  device_context->buffers.push_back(tensor_buffer);
  *tensor_buffer_handle =
      static_cast<LiteRtTensorBufferHandle>(device_context->buffers.size());
  return kLiteRtStatusOk;
}

LiteRtStatus UnregisterTensorBuffer(
    LiteRtDispatchDeviceContext device_context,
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  return kLiteRtStatusOk;
}

LiteRtStatus InvocationContextCreate(
    const LiteRtRuntimeContext* runtime_context,
    LiteRtDispatchDeviceContext device_context,
    LiteRtDispatchExecutableType exec_type,
    const LiteRtMemBuffer* exec_bytecode_buffer, const char* function_name,
    int num_inputs, int num_outputs,
    LiteRtDispatchInvocationContext* invocation_context) {
  auto* context = new LiteRtDispatchInvocationContextT();
  context->runtime_context = runtime_context;
  *invocation_context = context;
  return kLiteRtStatusOk;
}

LiteRtStatus InvocationContextDestroy(
    LiteRtDispatchInvocationContext invocation_context) {
  delete invocation_context;
  return kLiteRtStatusOk;
}

LiteRtStatus InvocationContextSetSchedulingInfo(
    LiteRtDispatchInvocationContext invocation_context,
    const LiteRtSchedulingInfo* scheduling_info) {
  return kLiteRtStatusOk;
}

LiteRtStatus InvocationContextSetOptions(
    LiteRtDispatchInvocationContext invocation_context, LiteRtOptions options) {
  return kLiteRtStatusOk;
}

LiteRtStatus Attach(LiteRtDispatchInvocationContext invocation_context,
                    int graph_index,
                    LiteRtTensorBufferHandle tensor_buffer_handle) {
  return kLiteRtStatusOk;
}

// The tests create models; they do not run what this library "compiled".
LiteRtStatus Invoke(LiteRtDispatchInvocationContext invocation_context) {
  return kLiteRtStatusOk;
}

LiteRtStatus CheckRuntimeCompatibility(LiteRtApiVersion api_version,
                                       LiteRtEnvironmentOptions env,
                                       LiteRtOptions options) {
  return kLiteRtStatusOk;
}

const LiteRtDispatchInterface_V1 kInterface = {
    .abi_header = {
        .struct_size = sizeof(LiteRtDispatchInterface_V1),
        .major_version = 1,
        .minor_version = 0,
        .reserved = 0,
    },
    .initialize = Initialize,
    .get_vendor_id = GetVendorId,
    .get_build_id = GetBuildId,
    .get_capabilities = GetCapabilities,
    .device_context_create = DeviceContextCreate,
    .device_context_destroy = DeviceContextDestroy,
    .get_input_requirements = GetInputRequirements,
    .get_output_requirements = GetOutputRequirements,
    .register_tensor_buffer = RegisterTensorBuffer,
    .unregister_tensor_buffer = UnregisterTensorBuffer,
    .invocation_context_create = InvocationContextCreate,
    .invocation_context_destroy = InvocationContextDestroy,
    .invocation_context_set_scheduling_info =
        InvocationContextSetSchedulingInfo,
    .attach_input = Attach,
    .attach_output = Attach,
    .detach_input = Attach,
    .detach_output = Attach,
    .invoke = Invoke,
    .check_runtime_compatibility = CheckRuntimeCompatibility,
    .invocation_context_set_options = InvocationContextSetOptions,
    .device_context_set_expected_functions = DeviceContextSetExpectedFunctions,
};

}  // namespace

extern "C" LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchQueryInterface(
    LiteRtDispatchInterfaceId interface_id,
    LiteRtApiVersion litert_runtime_version, LiteRtInterface* out_interface) {
  if (out_interface == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (litert_runtime_version.major >= 1 &&
      interface_id == kLiteRtInterfaceBasic) {
    *out_interface = &kInterface;
    return kLiteRtStatusOk;
  }
  return kLiteRtStatusErrorUnsupported;
}
