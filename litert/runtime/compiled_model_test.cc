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

#include "litert/runtime/compiled_model.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <ios>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/debugging/leak_check.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/detached_buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "ml_drift/cl/cl_command_queue.h"  // from @ml_drift
#include "ml_drift/cl/cl_context.h"  // from @ml_drift
#include "ml_drift/cl/environment.h"  // from @ml_drift
#include "ml_drift/cl/opencl_wrapper.h"  // from @ml_drift
#include "litert/c/internal/litert_accelerator_registration.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/internal/litert_tensor_buffer_registry.h"
#include "litert/c/litert_any.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_profiler.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/c/options/litert_cpu_options.h"
#include "litert/c/options/litert_runtime_options.h"
#include "litert/cc/internal/litert_consts.h"
#include "litert/cc/internal/litert_handle.h"
#include "litert/cc/litert_any.h"
#include "litert/cc/litert_api_types.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_layout.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_opaque_options.h"
#include "litert/cc/litert_ranked_tensor_type.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "litert/cc/litert_tensor_buffer_types.h"
#include "litert/cc/options/litert_cpu_options.h"
#include "litert/cc/options/litert_runtime_options.h"
#include "litert/core/build_stamp.h"
#include "litert/core/dispatch_op_schema.h"
#include "litert/core/model/model.h"
#include "litert/core/model/subgraph_call_graph.h"
#include "litert/core/options.h"
#include "litert/runtime/accelerator.h"
#include "litert/runtime/dispatch/dispatch_opaque_options.h"
#include "litert/runtime/external_litert_buffer_context.h"
#include "litert/runtime/open_cl_memory.h"
#include "litert/runtime/tensor_buffer.h"
#include "litert/runtime/tensor_buffer_requirements.h"
#include "litert/runtime/tfl_utils.h"
#include "litert/test/common.h"
#include "litert/test/matchers.h"
#include "litert/test/testdata/simple_model_test_vectors.h"
#include "ml_drift_delegate/delegate/buffer_handler_opencl.h"
#include "tflite/converter/allocation.h"
#include "tflite/builtin_ops.h"
#include "tflite/c/c_api_opaque.h"
#include "tflite/c/common.h"
#include "tflite/interpreter.h"
#include "tflite/schema/schema_generated.h"

namespace litert {
namespace {

using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::FloatNear;
using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::Pointwise;
using ::testing::litert::IsError;

// Creates a tensor buffer of the given tensor, buffer type, and size.
Expected<LiteRtTensorBufferT*> CreateBufferOfType(
    LiteRtEnvironment env, const LiteRtTensorT& tensor,
    LiteRtTensorBufferType buffer_type, size_t bytes) {
  const LiteRtRankedTensorType ranked_tensor_type =
      tensor.Type().second.ranked_tensor_type;

  LiteRtTensorBufferT* tensor_buffer;
  LITERT_RETURN_IF_ERROR(LiteRtCreateManagedTensorBuffer(
      env, buffer_type, &ranked_tensor_type, bytes, &tensor_buffer));

  return tensor_buffer;
}

// Creates input or output tensor buffers of the given model, buffer type and
// size.
Expected<std::vector<LiteRtTensorBufferT*>> CreateInputOutputBuffersOfType(
    LiteRtEnvironment env, LiteRtModelT& model, absl::string_view signature_key,
    LiteRtTensorBufferType buffer_type, size_t bytes, bool is_input) {
  LITERT_ASSIGN_OR_RETURN(const LiteRtSignatureT& signature,
                          model.FindSignature(signature_key));
  const LiteRtSubgraphT& subgraph = signature.GetSubgraph();

  const std::vector<LiteRtTensorT*>& tensors =
      is_input ? subgraph.Inputs() : subgraph.Outputs();

  std::vector<LiteRtTensorBufferT*> tensor_buffers;
  tensor_buffers.reserve(tensors.size());

  for (int i = 0; i < tensors.size(); ++i) {
    LITERT_ASSIGN_OR_RETURN(
        LiteRtTensorBufferT * tensor_buffer,
        CreateBufferOfType(env, *tensors[i], buffer_type, bytes));
    tensor_buffers.push_back(tensor_buffer);
  }
  return tensor_buffers;
}

// Creates input buffers of the given model, buffer type, and size.
Expected<std::vector<LiteRtTensorBufferT*>> CreateInputBuffersOfType(
    LiteRtEnvironment env, LiteRtModelT& model, absl::string_view signature_key,
    LiteRtTensorBufferType buffer_type, size_t bytes) {
  return CreateInputOutputBuffersOfType(env, model, signature_key, buffer_type,
                                        bytes, /*is_input=*/true);
}

// Creates output buffers of the given model, buffer type, and size.
Expected<std::vector<LiteRtTensorBufferT*>> CreateOutputBuffersOfType(
    LiteRtEnvironment env, LiteRtModelT& model, absl::string_view signature_key,
    LiteRtTensorBufferType buffer_type, size_t bytes) {
  return CreateInputOutputBuffersOfType(env, model, signature_key, buffer_type,
                                        bytes, /*is_input=*/false);
}

// Creates a tensor buffer of the given tensor and buffer requirements.
Expected<LiteRtTensorBufferT*> CreateBufferFromRequirements(
    LiteRtEnvironment env, const LiteRtTensorT& tensor,
    const LiteRtTensorBufferRequirementsT& requirements) {
  return CreateBufferOfType(env, tensor,
                            requirements.SupportedBufferTypes().at(0),
                            requirements.BufferSize());
}

// Creates input or output tensor buffers of the given model and requirements.
Expected<std::vector<LiteRtTensorBufferT*>>
CreateInputOutputBuffersFromRequirements(LiteRtEnvironment env,
                                         LiteRtModelT& model,
                                         absl::string_view signature_key,
                                         LiteRtCompiledModelT& compiled_model,
                                         bool is_input) {
  LITERT_ASSIGN_OR_RETURN(const LiteRtSignatureT& signature,
                          model.FindSignature(signature_key));
  const LiteRtSubgraphT& subgraph = signature.GetSubgraph();

  const std::vector<LiteRtTensorT*>& tensors =
      is_input ? subgraph.Inputs() : subgraph.Outputs();

  std::vector<LiteRtTensorBufferT*> tensor_buffers;
  tensor_buffers.reserve(tensors.size());

  for (int i = 0; i < tensors.size(); ++i) {
    Expected<const LiteRtTensorBufferRequirementsT*> requirements_expected =
        is_input ? compiled_model.GetInputBufferRequirements(signature_key, i)
                 : compiled_model.GetOutputBufferRequirements(signature_key, i);
    LITERT_ASSIGN_OR_RETURN(const LiteRtTensorBufferRequirementsT* requirements,
                            requirements_expected);

    LITERT_ASSIGN_OR_RETURN(
        LiteRtTensorBufferT * tensor_buffer,
        CreateBufferFromRequirements(env, *tensors[i], *requirements));
    tensor_buffers.push_back(tensor_buffer);
  }
  return tensor_buffers;
}

// Creates input buffers of the given model and requirements.
Expected<std::vector<LiteRtTensorBufferT*>> CreateInputBuffersFromRequirements(
    LiteRtEnvironment env, LiteRtModelT& model, absl::string_view signature_key,
    LiteRtCompiledModelT& compiled_model) {
  return CreateInputOutputBuffersFromRequirements(env, model, signature_key,
                                                  compiled_model,
                                                  /*is_input=*/true);
}

// Creates output buffers of the given model and requirements.
Expected<std::vector<LiteRtTensorBufferT*>> CreateOutputBuffersFromRequirements(
    LiteRtEnvironment env, LiteRtModelT& model, absl::string_view signature_key,
    LiteRtCompiledModelT& compiled_model) {
  return CreateInputOutputBuffersFromRequirements(env, model, signature_key,
                                                  compiled_model,
                                                  /*is_input=*/false);
}

// main (0) -> WHILE branches (1, 2); 2 -> a REDUCE body (3); 4 is unrelated.
litert::internal::SubgraphCallGraph ActiveSubgraphsTestGraph() {
  litert::internal::SubgraphCallGraph graph;
  graph.callees = {{1, 2}, {}, {3}, {}, {}};
  return graph;
}

TEST(CompiledModelActiveSubgraphsTest, AddsCalleesWhenOneHoldsADispatchOp) {
  // Dispatch op in the REDUCE body (3), reached from main through branch 2.
  EXPECT_THAT(litert::internal::ActiveSubgraphIndices(
                  ActiveSubgraphsTestGraph(), /*roots=*/{0},
                  /*dispatch_subgraphs=*/{3}, /*num_subgraphs=*/5),
              ElementsAre(0, 1, 2, 3));
  EXPECT_THAT(litert::internal::ActiveSubgraphIndices(
                  ActiveSubgraphsTestGraph(), /*roots=*/{2, 4},
                  /*dispatch_subgraphs=*/{3}, /*num_subgraphs=*/5),
              ElementsAre(2, 3, 4));
}

TEST(CompiledModelActiveSubgraphsTest, KeepsRootsWithoutDispatchOpInCallees) {
  // No dispatch op (CPU or GPU only), or only in a root or an unrelated
  // subgraph.
  EXPECT_THAT(litert::internal::ActiveSubgraphIndices(
                  ActiveSubgraphsTestGraph(), /*roots=*/{0},
                  /*dispatch_subgraphs=*/{}, /*num_subgraphs=*/5),
              ElementsAre(0));
  EXPECT_THAT(litert::internal::ActiveSubgraphIndices(
                  ActiveSubgraphsTestGraph(), /*roots=*/{0},
                  /*dispatch_subgraphs=*/{0, 4}, /*num_subgraphs=*/5),
              ElementsAre(0));
  EXPECT_THAT(litert::internal::ActiveSubgraphIndices(
                  std::nullopt, /*roots=*/{2, 0}, /*dispatch_subgraphs=*/{3},
                  /*num_subgraphs=*/5),
              ElementsAre(0, 2));
}

TEST(CompiledModelActiveSubgraphsTest,
     FallsBackToRootsOnSubgraphCountMismatch) {
  // The interpreter has 6 subgraphs, the recorded graph only 5.
  EXPECT_THAT(litert::internal::ActiveSubgraphIndices(
                  ActiveSubgraphsTestGraph(), /*roots=*/{0},
                  /*dispatch_subgraphs=*/{3}, /*num_subgraphs=*/6),
              ElementsAre(0));
}

TEST(CompiledModelTest, Basic) {
  // Environment setup.
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  // Create LiteRtModel and check signatures.
  std::string path = testing::GetTestFilePath(kModelFileName);
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
            kLiteRtStatusOk);

  absl::Span<LiteRtSignature> signatures = model->Signatures();
  ASSERT_EQ(signatures.size(), 1);
  absl::string_view signature_key = signatures[0]->Key();
  EXPECT_EQ(signature_key, litert::kDefaultSignatureKey);

  const std::vector<std::string>& input_names = signatures[0]->InputNames();
  EXPECT_THAT(input_names, ElementsAre("arg0", "arg1"));

  const std::vector<std::string>& output_names = signatures[0]->OutputNames();
  EXPECT_THAT(output_names, ElementsAre("tfl.add"));

  // Create CompiledModel with options.
  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorCpu),
            kLiteRtStatusOk);
  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options));
  LiteRtDestroyOptions(jit_compilation_options);

  // Check CompiledModel buffer requirements.
  // input and output expect host memory.
  LITERT_ASSERT_OK_AND_ASSIGN(
      const LiteRtTensorBufferRequirementsT* input_buffer_requirements_arg0,
      compiled_model->GetInputBufferRequirements(
          /*signature_key=*/litert::kDefaultSignatureKey,
          /*input_index=*/0));
  const std::vector<LiteRtTensorBufferType>& input_buffer_types_arg0 =
      input_buffer_requirements_arg0->SupportedBufferTypes();
  EXPECT_THAT(input_buffer_types_arg0,
              ElementsAre(kLiteRtTensorBufferTypeHostMemory));

  LITERT_ASSERT_OK_AND_ASSIGN(
      const LiteRtTensorBufferRequirementsT* input_buffer_requirements_arg1,
      compiled_model->GetInputBufferRequirements(
          /*signature_key=*/litert::kDefaultSignatureKey,
          /*input_index=*/1));
  const std::vector<LiteRtTensorBufferType>& input_buffer_types_arg1 =
      input_buffer_requirements_arg1->SupportedBufferTypes();
  EXPECT_THAT(input_buffer_types_arg1,
              ElementsAre(kLiteRtTensorBufferTypeHostMemory));

  LITERT_ASSERT_OK_AND_ASSIGN(
      const LiteRtTensorBufferRequirementsT* output_buffer_requirements,
      compiled_model->GetOutputBufferRequirements(
          /*signature_key=*/litert::kDefaultSignatureKey,
          /*output_index=*/0));
  const std::vector<LiteRtTensorBufferType>& output_buffer_types =
      output_buffer_requirements->SupportedBufferTypes();
  EXPECT_THAT(output_buffer_types,
              ElementsAre(kLiteRtTensorBufferTypeHostMemory));

  // Create and fill input and output LiteRtTensorBuffers. Buffers are
  // created to match CompiledModel's TensorBufferRequirements.
  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<LiteRtTensorBuffer> input_buffers,
      CreateInputBuffersFromRequirements(env_ptr, *model, signature_key,
                                         *compiled_model));
  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<LiteRtTensorBuffer> output_buffers,
      CreateOutputBuffersFromRequirements(env_ptr, *model, signature_key,
                                          *compiled_model));

  LiteRtTensorBuffer& input_0_buffer = input_buffers[0];
  {
    TensorBuffer cpu_buffer =
        TensorBuffer::WrapCObject(input_0_buffer, OwnHandle::kNo);
    cpu_buffer.Write<float>(
        absl::MakeConstSpan(kTestInput0Tensor, kTestInput0Size));
  }
  LiteRtTensorBuffer& input_1_buffer = input_buffers[1];
  {
    TensorBuffer cpu_buffer =
        TensorBuffer::WrapCObject(input_1_buffer, OwnHandle::kNo);
    cpu_buffer.Write<float>(
        absl::MakeConstSpan(kTestInput1Tensor, kTestInput1Size));
  }

  // Execute model.
  bool async = false;
  compiled_model->Run(signature_key, input_buffers, output_buffers, async);

  // Check model output.
  {
    void* host_mem_addr;
    ASSERT_EQ(LiteRtLockTensorBuffer(output_buffers[0], &host_mem_addr,
                                     kLiteRtTensorBufferLockModeRead),
              kLiteRtStatusOk);
    absl::Span<const float> output = absl::MakeSpan(
        static_cast<const float*>(host_mem_addr), kTestOutputSize);
    for (auto i = 0; i < kTestOutputSize; ++i) {
      ABSL_LOG(INFO) << output[i] << "\t" << kTestOutputTensor[i];
    }
    EXPECT_THAT(output, Pointwise(FloatNear(1e-5), kTestOutputTensor));
    ASSERT_EQ(LiteRtUnlockTensorBuffer(output_buffers[0]), kLiteRtStatusOk);
  }

  // Since Buffers in LiteRtTensorBuffer, we need to destroy them explicitly.
  for (auto& input_buffer : input_buffers) {
    LiteRtDestroyTensorBuffer(input_buffer);
  }
  for (auto& output_buffer : output_buffers) {
    LiteRtDestroyTensorBuffer(output_buffer);
  }

  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

TEST(CompiledModelTest,
     CompilationFailsWhenUnacceleratedOpsRemainWithoutCpuFallback) {
  // Environment setup.
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  // Create LiteRtModel and check signatures.
  std::string path = testing::GetTestFilePath(kModelFileName);
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
            kLiteRtStatusOk);

  // Create CompiledModel with options.
  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorNpu),
            kLiteRtStatusOk);
  EXPECT_THAT(
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options),
      IsError(kLiteRtStatusErrorCompilation));

  LiteRtDestroyOptions(jit_compilation_options);
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

// Regression test for https://github.com/google-ai-edge/LiteRT-LM/issues/4125:
// on a device that is not on the GPU compatibility list, no GPU accelerator is
// registered, and compiling for the GPU only failed with "Some ops are not
// accelerated ...", which did not say that the GPU is unavailable.
TEST(CompiledModelTest,
     CompilationFailureExplainsMissingGpuAcceleratorWithoutCpuFallback) {
  // Auto-register only the CPU accelerator, as on a device whose GPU is
  // rejected by the compatibility list. LiteRtCreateEnvironment (unlike
  // LiteRtEnvironmentT::CreateWithOptions) runs the automatic registration.
  LiteRtAny cpu_only;
  cpu_only.type = kLiteRtAnyTypeInt;
  cpu_only.int_value = kLiteRtHwAcceleratorCpu;
  const LiteRtEnvOption env_options[] = {
      LiteRtEnvOption{
          /*.tag=*/kLiteRtEnvOptionTagAutoRegisterAccelerators,
          /*.value=*/cpu_only,
      },
  };
  LiteRtEnvironment env_ptr = nullptr;
  ASSERT_EQ(LiteRtCreateEnvironment(/*num_options=*/1, env_options, &env_ptr),
            kLiteRtStatusOk);

  std::string path = testing::GetTestFilePath(kModelFileName);
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
            kLiteRtStatusOk);

  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorGpu),
            kLiteRtStatusOk);
  auto compiled_model =
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options);
  EXPECT_THAT(compiled_model, IsError(kLiteRtStatusErrorCompilation));
  if (!compiled_model) {
    EXPECT_THAT(
        compiled_model.Error().Message(),
        AllOf(HasSubstr("No GPU accelerator is registered"),
              HasSubstr("GPU compatibility list"), Not(HasSubstr("NPU"))));
  }

  LiteRtDestroyOptions(jit_compilation_options);
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

// A GPU accelerator that is registered but delegates no op, to exercise the
// partial-delegation error of CompiledModel::Create.
LiteRtStatus FakeGpuGetName(LiteRtAcceleratorConst, const char** name) {
  *name = "FakeGpuAccelerator";
  return kLiteRtStatusOk;
}

LiteRtStatus FakeGpuGetVersion(LiteRtAcceleratorConst, LiteRtApiVersion*) {
  return kLiteRtStatusOk;
}

LiteRtStatus FakeGpuGetHardwareSupport(LiteRtAcceleratorConst,
                                       LiteRtHwAcceleratorSet* hardware) {
  *hardware = kLiteRtHwAcceleratorGpu;
  return kLiteRtStatusOk;
}

LiteRtStatus FakeGpuCreateDelegate(LiteRtRuntimeContext*, LiteRtEnvironment,
                                   LiteRtAcceleratorConst, LiteRtOptions,
                                   LiteRtDelegateWrapper* delegate) {
  // No delegate: the accelerator delegates no op.
  *delegate = nullptr;
  return kLiteRtStatusOk;
}

void RegisterFakeGpuAccelerator(LiteRtEnvironment env) {
  LiteRtAccelerator accelerator;
  ASSERT_EQ(LiteRtCreateAccelerator(&accelerator), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetAcceleratorGetName(accelerator, FakeGpuGetName),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetAcceleratorGetVersion(accelerator, FakeGpuGetVersion),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetAcceleratorGetHardwareSupport(accelerator,
                                                   FakeGpuGetHardwareSupport),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetDelegateFunction(accelerator, FakeGpuCreateDelegate),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtRegisterAccelerator(env, accelerator, /*data=*/nullptr,
                                      /*ReleaseData=*/nullptr),
            kLiteRtStatusOk);
}

// When a requested accelerator is registered but does not delegate every op,
// the failure is a partial delegation, even if another requested accelerator
// (here the NPU) is not registered.
TEST(CompiledModelTest,
     CompilationFailureReportsPartialDelegationWhenRequestedGpuIsRegistered) {
  for (const LiteRtHwAcceleratorSet requested :
       {LiteRtHwAcceleratorSet{kLiteRtHwAcceleratorGpu},
        LiteRtHwAcceleratorSet{kLiteRtHwAcceleratorGpu |
                               kLiteRtHwAcceleratorNpu}}) {
    SCOPED_TRACE(absl::StrCat("requested accelerators: ", requested));
    LiteRtAny none;
    none.type = kLiteRtAnyTypeInt;
    none.int_value = kLiteRtHwAcceleratorNone;
    const LiteRtEnvOption env_options[] = {
        LiteRtEnvOption{
            /*.tag=*/kLiteRtEnvOptionTagAutoRegisterAccelerators,
            /*.value=*/none,
        },
    };
    LiteRtEnvironment env_ptr = nullptr;
    ASSERT_EQ(LiteRtCreateEnvironment(/*num_options=*/1, env_options, &env_ptr),
              kLiteRtStatusOk);
    RegisterFakeGpuAccelerator(env_ptr);

    std::string path = testing::GetTestFilePath(kModelFileName);
    LiteRtModel model;
    ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
              kLiteRtStatusOk);

    LiteRtOptions jit_compilation_options;
    ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
    ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                   requested),
              kLiteRtStatusOk);
    auto compiled_model =
        LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options);
    EXPECT_THAT(compiled_model, IsError(kLiteRtStatusErrorCompilation));
    if (!compiled_model) {
      EXPECT_THAT(compiled_model.Error().Message(),
                  AllOf(HasSubstr("Some ops are not accelerated"),
                        Not(HasSubstr("is registered"))));
    }

    LiteRtDestroyOptions(jit_compilation_options);
    LiteRtDestroyModel(model);
    LiteRtDestroyEnvironment(env_ptr);
  }
}

// The data of a delegate created with the fully-delegated hint that takes only
// the MUL op of cos_mul.tflite (COS, then MUL): ModifyGraphWithDelegate fails
// with kTfLiteApplicationError and leaves the delegate's kernel in the graph.
// As in real delegates, the kernel uses the delegate's data when it is freed.
struct PartialHintDelegateData {
  bool* kernels_freed_before_delete;
  int created_kernels = 0;
  int live_kernels = 0;
};

TfLiteStatus PartialHintDelegatePrepare(TfLiteOpaqueContext* context,
                                        TfLiteOpaqueDelegate* delegate,
                                        void* data) {
  TfLiteIntArray* execution_plan;
  TF_LITE_ENSURE_STATUS(
      TfLiteOpaqueContextGetExecutionPlan(context, &execution_plan));
  std::vector<int> mul_nodes;
  for (int i = 0; i < execution_plan->size; ++i) {
    TfLiteOpaqueNode* node;
    TfLiteOperator* op;
    TF_LITE_ENSURE_STATUS(TfLiteOpaqueContextGetNodeAndRegistration(
        context, execution_plan->data[i], &node, &op));
    if (TfLiteOperatorGetBuiltInCode(op) == kTfLiteBuiltinMul) {
      mul_nodes.push_back(execution_plan->data[i]);
    }
  }
  TfLiteOperator* kernel =
      TfLiteOperatorCreate(kTfLiteBuiltinDelegate, "PartialHintDelegate",
                           /*version=*/1, /*user_data=*/nullptr);
  TfLiteOperatorSetInitWithData(
      kernel,
      [](void* user_data, TfLiteOpaqueContext* context, const char* buffer,
         size_t length) -> void* {
        const auto* params =
            reinterpret_cast<const TfLiteOpaqueDelegateParams*>(buffer);
        auto* delegate_data =
            static_cast<PartialHintDelegateData*>(params->delegate_data);
        ++delegate_data->created_kernels;
        ++delegate_data->live_kernels;
        return delegate_data;
      });
  TfLiteOperatorSetFreeWithData(
      kernel, [](void* user_data, TfLiteOpaqueContext* context, void* buffer) {
        --static_cast<PartialHintDelegateData*>(buffer)->live_kernels;
      });
  TfLiteIntArray* nodes = TfLiteIntArrayCreate(mul_nodes.size());
  for (int i = 0; i < nodes->size; ++i) {
    nodes->data[i] = mul_nodes[i];
  }
  // Transfers the ownership of `kernel` to the context.
  const TfLiteStatus status =
      TfLiteOpaqueContextReplaceNodeSubsetsWithDelegateKernels(context, kernel,
                                                               nodes, delegate);
  TfLiteIntArrayFree(nodes);
  return status;
}

void DeletePartialHintDelegate(TfLiteOpaqueDelegate* delegate) {
  auto* data = static_cast<PartialHintDelegateData*>(
      TfLiteOpaqueDelegateGetData(delegate));
  *data->kernels_freed_before_delete =
      data->created_kernels > 0 && data->live_kernels == 0;
  delete data;
  TfLiteOpaqueDelegateDelete(delegate);
}

LiteRtStatus PartialHintGpuCreateDelegate(LiteRtRuntimeContext* runtime_context,
                                          LiteRtEnvironment,
                                          LiteRtAcceleratorConst accelerator,
                                          LiteRtOptions,
                                          LiteRtDelegateWrapper* delegate) {
  TfLiteOpaqueDelegateBuilder builder{};
  builder.data =
      new PartialHintDelegateData{static_cast<bool*>(accelerator->data)};
  builder.Prepare = PartialHintDelegatePrepare;
  builder.flags = kTfLiteDelegateFlagsHintFullyDelegatedToSingleDelegate;
  return runtime_context->wrap_delegate(TfLiteOpaqueDelegateCreate(&builder),
                                        DeletePartialHintDelegate, delegate);
}

void RegisterPartialHintGpuAccelerator(LiteRtEnvironment env,
                                       bool* kernels_freed_before_delete) {
  LiteRtAccelerator accelerator;
  ASSERT_EQ(LiteRtCreateAccelerator(&accelerator), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetAcceleratorGetName(accelerator, FakeGpuGetName),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetAcceleratorGetVersion(accelerator, FakeGpuGetVersion),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetAcceleratorGetHardwareSupport(accelerator,
                                                   FakeGpuGetHardwareSupport),
            kLiteRtStatusOk);
  ASSERT_EQ(
      LiteRtSetDelegateFunction(accelerator, PartialHintGpuCreateDelegate),
      kLiteRtStatusOk);
  ASSERT_EQ(
      LiteRtRegisterAccelerator(env, accelerator, kernels_freed_before_delete,
                                /*ReleaseData=*/nullptr),
      kLiteRtStatusOk);
}

// When a delegate fails to apply but leaves its kernels in the graph, the
// compiled model keeps the delegate until the interpreter, and with it the
// delegate's kernels, is destroyed.
TEST(CompiledModelTest, DelegateOutlivesInterpreterWhenDelegationFails) {
  LiteRtAny none;
  none.type = kLiteRtAnyTypeInt;
  none.int_value = kLiteRtHwAcceleratorNone;
  const LiteRtEnvOption env_options[] = {
      LiteRtEnvOption{
          /*.tag=*/kLiteRtEnvOptionTagAutoRegisterAccelerators,
          /*.value=*/none,
      },
  };
  LiteRtEnvironment env_ptr = nullptr;
  ASSERT_EQ(LiteRtCreateEnvironment(/*num_options=*/1, env_options, &env_ptr),
            kLiteRtStatusOk);
  bool kernels_freed_before_delete = false;
  RegisterPartialHintGpuAccelerator(env_ptr, &kernels_freed_before_delete);

  std::string path = testing::GetTestFilePath("cos_mul.tflite");
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
            kLiteRtStatusOk);

  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorGpu),
            kLiteRtStatusOk);
  auto compiled_model =
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options);
  EXPECT_THAT(compiled_model, IsError(kLiteRtStatusErrorRuntimeFailure));
  if (!compiled_model) {
    EXPECT_THAT(compiled_model.Error().Message(),
                HasSubstr("Failed to modify graph with delegate"));
  }
  // Create destroyed the compiled model and the delegate before it returned.
  EXPECT_TRUE(kernels_freed_before_delete);

  LiteRtDestroyOptions(jit_compilation_options);
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

TEST(CompiledModelTest, UseAhwbBuffer) {
#if !defined(__ANDROID__)
  GTEST_SKIP() << "The rest of this test is specific to Android devices";
#endif
  // Environment setup.
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  // Create LiteRtModel and check signatures.
  std::string path = testing::GetTestFilePath(kModelFileName);
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
            kLiteRtStatusOk);

  absl::Span<LiteRtSignature> signatures = model->Signatures();
  ASSERT_EQ(signatures.size(), 1);
  absl::string_view signature_key = signatures[0]->Key();
  EXPECT_EQ(signature_key, litert::kDefaultSignatureKey);

  const std::vector<std::string>& input_names = signatures[0]->InputNames();
  EXPECT_THAT(input_names, ElementsAre("arg0", "arg1"));

  const std::vector<std::string>& output_names = signatures[0]->OutputNames();
  EXPECT_THAT(output_names, ElementsAre("tfl.add"));

  // Create CompiledModel with options.
  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorCpu),
            kLiteRtStatusOk);
  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options));
  LiteRtDestroyOptions(jit_compilation_options);

  // Check input and output buffer requirements expect host memory.
  LITERT_ASSERT_OK_AND_ASSIGN(
      const LiteRtTensorBufferRequirementsT* input_buffer_requirements_arg0,
      compiled_model->GetInputBufferRequirements(
          /*signature_key=*/litert::kDefaultSignatureKey,
          /*input_index=*/0));
  const std::vector<LiteRtTensorBufferType>& input_buffer_types_arg0 =
      input_buffer_requirements_arg0->SupportedBufferTypes();
  EXPECT_THAT(input_buffer_types_arg0,
              ElementsAre(kLiteRtTensorBufferTypeHostMemory));

  LITERT_ASSERT_OK_AND_ASSIGN(
      const LiteRtTensorBufferRequirementsT* input_buffer_requirements_arg1,
      compiled_model->GetInputBufferRequirements(
          /*signature_key=*/litert::kDefaultSignatureKey,
          /*input_index=*/1));
  const std::vector<LiteRtTensorBufferType>& input_buffer_types_arg1 =
      input_buffer_requirements_arg1->SupportedBufferTypes();
  EXPECT_THAT(input_buffer_types_arg1,
              ElementsAre(kLiteRtTensorBufferTypeHostMemory));

  LITERT_ASSERT_OK_AND_ASSIGN(
      const LiteRtTensorBufferRequirementsT* output_buffer_requirements,
      compiled_model->GetOutputBufferRequirements(
          /*signature_key=*/litert::kDefaultSignatureKey,
          /*output_index=*/0));
  const std::vector<LiteRtTensorBufferType>& output_buffer_types =
      output_buffer_requirements->SupportedBufferTypes();
  EXPECT_THAT(output_buffer_types,
              ElementsAre(kLiteRtTensorBufferTypeHostMemory));

  // Create and fill input and output buffers. CompiledModel's
  // TensorBufferRequirements expect host memory,but we create AHWB buffers.
  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<LiteRtTensorBuffer> input_buffers,
      CreateInputBuffersOfType(env_ptr, *model, signature_key,
                               kLiteRtTensorBufferTypeAhwb,
                               sizeof(float) * kTestInput0Size));

  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<LiteRtTensorBuffer> output_buffers,
      CreateOutputBuffersOfType(env_ptr, *model, signature_key,
                                kLiteRtTensorBufferTypeAhwb,
                                sizeof(float) * kTestOutputSize));

  LiteRtTensorBuffer& input_0_buffer = input_buffers[0];
  EXPECT_EQ(input_0_buffer->buffer_type(), kLiteRtTensorBufferTypeAhwb);
  {
    TensorBuffer ahwb_buffer =
        TensorBuffer::WrapCObject(input_0_buffer, OwnHandle::kNo);
    ahwb_buffer.Write<float>(
        absl::MakeConstSpan(kTestInput0Tensor, kTestInput0Size));
  }
  LiteRtTensorBuffer& input_1_buffer = input_buffers[1];
  {
    TensorBuffer ahwb_buffer =
        TensorBuffer::WrapCObject(input_1_buffer, OwnHandle::kNo);
    ahwb_buffer.Write<float>(
        absl::MakeConstSpan(kTestInput1Tensor, kTestInput1Size));
  }

  // Execute model.
  bool async = false;
  compiled_model->Run(signature_key, input_buffers, output_buffers, async);

  // Check model output.
  {
    void* host_mem_addr;
    ASSERT_EQ(LiteRtLockTensorBuffer(output_buffers[0], &host_mem_addr,
                                     kLiteRtTensorBufferLockModeRead),
              kLiteRtStatusOk);
    absl::Span<const float> output = absl::MakeSpan(
        static_cast<const float*>(host_mem_addr), kTestOutputSize);
    for (auto i = 0; i < kTestOutputSize; ++i) {
      ABSL_LOG(INFO) << output[i] << "\t" << kTestOutputTensor[i];
    }
    EXPECT_THAT(output, Pointwise(FloatNear(1e-5), kTestOutputTensor));
    ASSERT_EQ(LiteRtUnlockTensorBuffer(output_buffers[0]), kLiteRtStatusOk);
  }

  // Since Buffers in LiteRtTensorBuffer, we need to destroy them explicitly.
  for (auto& input_buffer : input_buffers) {
    LiteRtDestroyTensorBuffer(input_buffer);
  }
  for (auto& output_buffer : output_buffers) {
    LiteRtDestroyTensorBuffer(output_buffer);
  }

  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

TEST(CompiledModelTest, UseOpenCLBuffer) {
#if defined(_WIN32)
  GTEST_SKIP() << "OpenCL buffer coverage is not linked on Windows.";
#else
  // MSAN does not support GPU tests.
#if defined(MEMORY_SANITIZER) || defined(THREAD_SANITIZER)
  GTEST_SKIP() << "GPU tests are not supported In msan";
#endif

  if (!litert::internal::OpenClMemory::IsSupported()) {
    GTEST_SKIP() << "OpenCL memory is not supported on this platform; "
                    "skipping the test";
  }
  // To workaround the memory leak in Nvidia's driver
  absl::LeakCheckDisabler disable_leak_check;

  // Environment setup.
  if (!ml_drift::cl::LoadOpenCL().ok()) {
    GTEST_SKIP() << "OpenCL could not be loaded; skipping the test";
  }

  ml_drift::cl::Environment cl_env;
  LITERT_ASSERT_OK(ml_drift::cl::CreateEnvironment(&cl_env));

  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtAny context_id,
      litert::ToLiteRtAny(litert::LiteRtVariant(
          reinterpret_cast<int64_t>(cl_env.context().context()))));

  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtAny queue_id,
      litert::ToLiteRtAny(litert::LiteRtVariant(
          reinterpret_cast<int64_t>(cl_env.queue()->queue()))));

  const std::array<LiteRtEnvOption, 2> environment_options = {
      LiteRtEnvOption{
          /*.tag=*/kLiteRtEnvOptionTagOpenClContext,
          /*.value=*/context_id,
      },
      LiteRtEnvOption{
          /*.tag=*/kLiteRtEnvOptionTagOpenClCommandQueue,
          /*.value=*/queue_id,
      },
  };

  LiteRtEnvironment env_ptr;
  LITERT_ASSERT_OK(LiteRtCreateEnvironment(
      environment_options.size(), environment_options.data(), &env_ptr));

  LiteRtRegisterTensorBufferHandlers(
      env_ptr, kLiteRtTensorBufferTypeOpenClBuffer, LiteRtCreateOpenClMemory,
      LiteRtDestroyOpenClMemory, LiteRtLockOpenClMemory,
      LiteRtUnlockOpenClMemory, LiteRtClearOpenClMemory,
      LiteRtImportOpenClMemory, kLiteRtEnvOptionTagOpenClContext,
      kLiteRtEnvOptionTagOpenClCommandQueue);

  // Create LiteRtModel and check signatures.
  std::string path = testing::GetTestFilePath(kModelFileName);
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
            kLiteRtStatusOk);

  absl::Span<LiteRtSignature> signatures = model->Signatures();
  ASSERT_EQ(signatures.size(), 1);
  absl::string_view signature_key = signatures[0]->Key();
  EXPECT_EQ(signature_key, litert::kDefaultSignatureKey);

  const std::vector<std::string>& input_names = signatures[0]->InputNames();
  EXPECT_THAT(input_names, ElementsAre("arg0", "arg1"));

  const std::vector<std::string>& output_names = signatures[0]->OutputNames();
  EXPECT_THAT(output_names, ElementsAre("tfl.add"));

  // Create CompiledModel with options.
  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorCpu),
            kLiteRtStatusOk);
  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options));
  LiteRtDestroyOptions(jit_compilation_options);

  // Check ComiledModel buffer requirements.
  // input and output expect host memory.
  LITERT_ASSERT_OK_AND_ASSIGN(
      const LiteRtTensorBufferRequirementsT* input_buffer_requirements_arg0,
      compiled_model->GetInputBufferRequirements(
          /*signature_key=*/litert::kDefaultSignatureKey,
          /*input_index=*/0));
  const std::vector<LiteRtTensorBufferType>& input_buffer_types_arg0 =
      input_buffer_requirements_arg0->SupportedBufferTypes();
  EXPECT_THAT(input_buffer_types_arg0,
              ElementsAre(kLiteRtTensorBufferTypeHostMemory));

  LITERT_ASSERT_OK_AND_ASSIGN(
      const LiteRtTensorBufferRequirementsT* input_buffer_requirements_arg1,
      compiled_model->GetInputBufferRequirements(
          /*signature_key=*/litert::kDefaultSignatureKey,
          /*input_index=*/1));
  const std::vector<LiteRtTensorBufferType>& input_buffer_types_arg1 =
      input_buffer_requirements_arg1->SupportedBufferTypes();
  EXPECT_THAT(input_buffer_types_arg1,
              ElementsAre(kLiteRtTensorBufferTypeHostMemory));

  LITERT_ASSERT_OK_AND_ASSIGN(
      const LiteRtTensorBufferRequirementsT* output_buffer_requirements,
      compiled_model->GetOutputBufferRequirements(
          /*signature_key=*/litert::kDefaultSignatureKey,
          /*output_index=*/0));
  const std::vector<LiteRtTensorBufferType>& output_buffer_types =
      output_buffer_requirements->SupportedBufferTypes();
  EXPECT_THAT(output_buffer_types,
              ElementsAre(kLiteRtTensorBufferTypeHostMemory));

  // Create and fill input and output buffers. CompiledModel's
  // TensorBufferRequirements expect host memory,but we create OpenCL buffers.
  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<LiteRtTensorBuffer> input_buffers,
      CreateInputBuffersOfType(env_ptr, *model, signature_key,
                               kLiteRtTensorBufferTypeOpenClBuffer,
                               sizeof(float) * kTestInput0Size));

  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<LiteRtTensorBuffer> output_buffers,
      CreateOutputBuffersOfType(env_ptr, *model, signature_key,
                                kLiteRtTensorBufferTypeOpenClBuffer,
                                sizeof(float) * kTestOutputSize));

  // Fill model inputs.
  LiteRtTensorBuffer& input_0_buffer = input_buffers[0];
  EXPECT_EQ(input_0_buffer->buffer_type(), kLiteRtTensorBufferTypeOpenClBuffer);
  {
    TensorBuffer opencl_buffer =
        TensorBuffer::WrapCObject(input_0_buffer, OwnHandle::kNo);
    opencl_buffer.Write<float>(
        absl::MakeConstSpan(kTestInput0Tensor, kTestInput0Size));
  }
  LiteRtTensorBuffer& input_1_buffer = input_buffers[1];
  {
    TensorBuffer opencl_buffer =
        TensorBuffer::WrapCObject(input_1_buffer, OwnHandle::kNo);
    opencl_buffer.Write<float>(
        absl::MakeConstSpan(kTestInput1Tensor, kTestInput1Size));
  }

  // Execute model.
  bool async = false;
  compiled_model->Run(signature_key, input_buffers, output_buffers, async);

  // Check model output.
  {
    void* host_mem_addr;
    ASSERT_EQ(LiteRtLockTensorBuffer(output_buffers[0], &host_mem_addr,
                                     kLiteRtTensorBufferLockModeRead),
              kLiteRtStatusOk);
    absl::Span<const float> output = absl::MakeSpan(
        static_cast<const float*>(host_mem_addr), kTestOutputSize);
    for (auto i = 0; i < kTestOutputSize; ++i) {
      ABSL_LOG(INFO) << output[i] << "\t" << kTestOutputTensor[i];
    }
    EXPECT_THAT(output, Pointwise(FloatNear(1e-5), kTestOutputTensor));

    ASSERT_EQ(LiteRtUnlockTensorBuffer(output_buffers[0]), kLiteRtStatusOk);
  }

  // Since Buffers in LiteRtTensorBuffer, we need to destroy them explicitly.
  for (auto& input_buffer : input_buffers) {
    LiteRtDestroyTensorBuffer(input_buffer);
  }
  for (auto& output_buffer : output_buffers) {
    LiteRtDestroyTensorBuffer(output_buffer);
  }

  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
#endif
}

TEST(CompiledModelTest, WithProfiler) {
  // Environment setup.
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  // Create LiteRtModel and check signatures.
  std::string path = testing::GetTestFilePath(kModelFileName);
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
            kLiteRtStatusOk);

  absl::Span<LiteRtSignature> signatures = model->Signatures();
  ASSERT_EQ(signatures.size(), 1);
  absl::string_view signature_key = signatures[0]->Key();
  EXPECT_EQ(signature_key, litert::kDefaultSignatureKey);

  const std::vector<std::string>& input_names = signatures[0]->InputNames();
  EXPECT_THAT(input_names, ElementsAre("arg0", "arg1"));

  const std::vector<std::string>& output_names = signatures[0]->OutputNames();
  EXPECT_THAT(output_names, ElementsAre("tfl.add"));

  // Create CompiledModel with options.
  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorCpu),
            kLiteRtStatusOk);
  LITERT_ASSIGN_OR_ABORT(auto runtime_options, RuntimeOptions::Create());
  runtime_options.SetEnableProfiling(/*enabled=*/true);
  const char* identifier;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  ASSERT_EQ(LrtGetOpaqueRuntimeOptionsData(runtime_options.Get(), &identifier,
                                           &payload, &payload_deleter),
            kLiteRtStatusOk);
  LiteRtOpaqueOptions opaque_opts = nullptr;
  ASSERT_EQ(LiteRtCreateOpaqueOptions(identifier, payload, payload_deleter,
                                      &opaque_opts),
            kLiteRtStatusOk);
  litert::OpaqueOptions opaque_runtime_options =
      litert::OpaqueOptions::WrapCObject(opaque_opts, litert::OwnHandle::kYes);
  ASSERT_EQ(LiteRtAddOpaqueOptions(jit_compilation_options,
                                   opaque_runtime_options.Release()),
            kLiteRtStatusOk);

  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options));
  LiteRtDestroyOptions(jit_compilation_options);

  // Create profiler.
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtProfiler profiler,
                              compiled_model->GetProfiler());
  ASSERT_EQ(LiteRtStartProfiler(profiler), kLiteRtStatusOk);

  // Check CompiledModel buffer requirements.
  // input and output expect host memory.
  LITERT_ASSERT_OK_AND_ASSIGN(
      const LiteRtTensorBufferRequirementsT* input_buffer_requirements_arg0,
      compiled_model->GetInputBufferRequirements(
          /*signature_key=*/litert::kDefaultSignatureKey,
          /*input_index=*/0));
  const std::vector<LiteRtTensorBufferType>& input_buffer_types_arg0 =
      input_buffer_requirements_arg0->SupportedBufferTypes();
  EXPECT_THAT(input_buffer_types_arg0,
              ElementsAre(kLiteRtTensorBufferTypeHostMemory));

  LITERT_ASSERT_OK_AND_ASSIGN(
      const LiteRtTensorBufferRequirementsT* input_buffer_requirements_arg1,
      compiled_model->GetInputBufferRequirements(
          /*signature_key=*/litert::kDefaultSignatureKey,
          /*input_index=*/1));
  const std::vector<LiteRtTensorBufferType>& input_buffer_types_arg1 =
      input_buffer_requirements_arg1->SupportedBufferTypes();
  EXPECT_THAT(input_buffer_types_arg1,
              ElementsAre(kLiteRtTensorBufferTypeHostMemory));

  LITERT_ASSERT_OK_AND_ASSIGN(
      const LiteRtTensorBufferRequirementsT* output_buffer_requirements,
      compiled_model->GetOutputBufferRequirements(
          /*signature_key=*/litert::kDefaultSignatureKey,
          /*output_index=*/0));
  const std::vector<LiteRtTensorBufferType>& output_buffer_types =
      output_buffer_requirements->SupportedBufferTypes();
  EXPECT_THAT(output_buffer_types,
              ElementsAre(kLiteRtTensorBufferTypeHostMemory));

  // Create and fill input and output LiteRtTensorBuffers. Buffers are
  // created to match CompiledModel's TensorBufferRequirements.
  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<LiteRtTensorBuffer> input_buffers,
      CreateInputBuffersFromRequirements(env_ptr, *model, signature_key,
                                         *compiled_model));
  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<LiteRtTensorBuffer> output_buffers,
      CreateOutputBuffersFromRequirements(env_ptr, *model, signature_key,
                                          *compiled_model));

  LiteRtTensorBuffer& input_0_buffer = input_buffers[0];
  {
    TensorBuffer cpu_buffer =
        TensorBuffer::WrapCObject(input_0_buffer, OwnHandle::kNo);
    cpu_buffer.Write<float>(
        absl::MakeConstSpan(kTestInput0Tensor, kTestInput0Size));
  }
  LiteRtTensorBuffer& input_1_buffer = input_buffers[1];
  {
    TensorBuffer cpu_buffer =
        TensorBuffer::WrapCObject(input_1_buffer, OwnHandle::kNo);
    cpu_buffer.Write<float>(
        absl::MakeConstSpan(kTestInput1Tensor, kTestInput1Size));
  }

  // Execute model.
  bool async = false;
  compiled_model->Run(signature_key, input_buffers, output_buffers, async);

  // Check model output.
  {
    void* host_mem_addr;
    ASSERT_EQ(LiteRtLockTensorBuffer(output_buffers[0], &host_mem_addr,
                                     kLiteRtTensorBufferLockModeRead),
              kLiteRtStatusOk);
    absl::Span<const float> output = absl::MakeSpan(
        static_cast<const float*>(host_mem_addr), kTestOutputSize);
    for (auto i = 0; i < kTestOutputSize; ++i) {
      ABSL_LOG(INFO) << output[i] << "\t" << kTestOutputTensor[i];
    }
    EXPECT_THAT(output, Pointwise(FloatNear(1e-5), kTestOutputTensor));
    ASSERT_EQ(LiteRtUnlockTensorBuffer(output_buffers[0]), kLiteRtStatusOk);
  }

  ASSERT_EQ(LiteRtStopProfiler(profiler), kLiteRtStatusOk);
  ASSERT_GT(profiler->GetNumEvents(), 2);
  ABSL_LOG(INFO) << "Profiler events: " << profiler->GetProfiledEventsString();
  // Since Buffers in LiteRtTensorBuffer, we need to destroy them explicitly.
  for (auto& input_buffer : input_buffers) {
    LiteRtDestroyTensorBuffer(input_buffer);
  }
  for (auto& output_buffer : output_buffers) {
    LiteRtDestroyTensorBuffer(output_buffer);
  }

  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

TEST(CompiledModelTest, WithCpuOptions) {
  // Environment setup.
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  // Create LiteRtModel.
  std::string path = testing::GetTestFilePath(kModelFileName);
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
            kLiteRtStatusOk);

  // Create CompiledModel with options.
  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorCpu),
            kLiteRtStatusOk);

  LITERT_ASSIGN_OR_ABORT(auto cpu_options, CpuOptions::Create());
  ASSERT_TRUE(cpu_options.SetNumThreads(2));
  const char* identifier;
  void* payload;
  void (*payload_deleter)(void*);
  ASSERT_EQ(LrtGetOpaqueCpuOptionsData(cpu_options.Get(), &identifier, &payload,
                                       &payload_deleter),
            kLiteRtStatusOk);

  LiteRtOpaqueOptions opaque_cpu_options_handle;
  ASSERT_EQ(LiteRtCreateOpaqueOptions(identifier, payload, payload_deleter,
                                      &opaque_cpu_options_handle),
            kLiteRtStatusOk);

  ASSERT_EQ(LiteRtAddOpaqueOptions(jit_compilation_options,
                                   opaque_cpu_options_handle),
            kLiteRtStatusOk);

  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options));
  LiteRtDestroyOptions(jit_compilation_options);

  // We can't easily verify the internal state of the interpreter here without
  // exposing more internals, but successful creation implies the options were
  // parsed without error. In a real integration test, we might check
  // performance or use a mock interpreter if available. For now, we rely on the
  // fact that `compiled_model.cc` parses the options and would log a warning or
  // fail if parsing failed (though currently it warns).

  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

TEST(CompiledModelTest, ErrorReporterBufferMode) {
  // Environment setup.
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  // Create LiteRtModel.
  std::string path = testing::GetTestFilePath(kModelFileName);
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
            kLiteRtStatusOk);

  // Create CompiledModel with options.
  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorCpu),
            kLiteRtStatusOk);
  LITERT_ASSIGN_OR_ABORT(auto runtime_options, RuntimeOptions::Create());
  runtime_options.SetErrorReporterMode(
      LiteRtErrorReporterMode::kLiteRtErrorReporterModeBuffer);
  const char* identifier;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  ASSERT_EQ(LrtGetOpaqueRuntimeOptionsData(runtime_options.Get(), &identifier,
                                           &payload, &payload_deleter),
            kLiteRtStatusOk);
  LiteRtOpaqueOptions opaque_opts = nullptr;
  ASSERT_EQ(LiteRtCreateOpaqueOptions(identifier, payload, payload_deleter,
                                      &opaque_opts),
            kLiteRtStatusOk);
  litert::OpaqueOptions opaque_runtime_options =
      litert::OpaqueOptions::WrapCObject(opaque_opts, litert::OwnHandle::kYes);
  ASSERT_EQ(LiteRtAddOpaqueOptions(jit_compilation_options,
                                   opaque_runtime_options.Release()),
            kLiteRtStatusOk);

  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options));
  LiteRtDestroyOptions(jit_compilation_options);

  // Report some errors
  compiled_model->ReportError("Test error 1: %d", 100);
  compiled_model->ReportError("Test error 2: %s", "failed operation");
  compiled_model->ReportError("Test error 3");

  // Get error messages
  auto messages_result = compiled_model->GetErrorMessages();
  ASSERT_TRUE(messages_result);
  std::string messages = *messages_result;

  // Verify all errors are captured
  EXPECT_THAT(messages, ::testing::HasSubstr("Test error 1: 100"));
  EXPECT_THAT(messages, ::testing::HasSubstr("Test error 2: failed operation"));
  EXPECT_THAT(messages, ::testing::HasSubstr("Test error 3"));

  // Clear errors
  auto clear_result = compiled_model->ClearErrors();
  ASSERT_TRUE(clear_result);

  // Verify errors are cleared
  messages_result = compiled_model->GetErrorMessages();
  ASSERT_TRUE(messages_result);
  EXPECT_EQ(*messages_result, "");

  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

TEST(CompiledModelTest, ErrorReporterStderrMode) {
  // Environment setup.
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  // Create LiteRtModel.
  std::string path = testing::GetTestFilePath(kModelFileName);
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
            kLiteRtStatusOk);

  // Create CompiledModel with options.
  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorCpu),
            kLiteRtStatusOk);
  LITERT_ASSIGN_OR_ABORT(auto runtime_options, RuntimeOptions::Create());
  runtime_options.SetErrorReporterMode(
      LiteRtErrorReporterMode::kLiteRtErrorReporterModeStderr);
  const char* identifier;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  ASSERT_EQ(LrtGetOpaqueRuntimeOptionsData(runtime_options.Get(), &identifier,
                                           &payload, &payload_deleter),
            kLiteRtStatusOk);
  LiteRtOpaqueOptions opaque_opts = nullptr;
  ASSERT_EQ(LiteRtCreateOpaqueOptions(identifier, payload, payload_deleter,
                                      &opaque_opts),
            kLiteRtStatusOk);
  litert::OpaqueOptions opaque_runtime_options =
      litert::OpaqueOptions::WrapCObject(opaque_opts, litert::OwnHandle::kYes);
  ASSERT_EQ(LiteRtAddOpaqueOptions(jit_compilation_options,
                                   opaque_runtime_options.Release()),
            kLiteRtStatusOk);

  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options));
  LiteRtDestroyOptions(jit_compilation_options);

  // Report errors (they will go to stderr)
  compiled_model->ReportError("Test stderr error: %d", 42);

  // ClearErrors and GetErrorMessages should fail for stderr mode
  auto clear_result = compiled_model->ClearErrors();
  EXPECT_FALSE(clear_result);
  EXPECT_EQ(clear_result.Error().Status(), kLiteRtStatusErrorUnsupported);

  auto messages_result = compiled_model->GetErrorMessages();
  EXPECT_FALSE(messages_result);
  EXPECT_EQ(messages_result.Error().Status(), kLiteRtStatusErrorUnsupported);

  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

TEST(CompiledModelTest, ErrorReporterNoneMode) {
  // Environment setup.
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  // Create LiteRtModel.
  std::string path = testing::GetTestFilePath(kModelFileName);
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
            kLiteRtStatusOk);

  // Create CompiledModel with options.
  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorCpu),
            kLiteRtStatusOk);
  LITERT_ASSIGN_OR_ABORT(auto runtime_options, RuntimeOptions::Create());
  runtime_options.SetErrorReporterMode(
      LiteRtErrorReporterMode::kLiteRtErrorReporterModeNone);
  const char* identifier;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  ASSERT_EQ(LrtGetOpaqueRuntimeOptionsData(runtime_options.Get(), &identifier,
                                           &payload, &payload_deleter),
            kLiteRtStatusOk);
  LiteRtOpaqueOptions opaque_opts = nullptr;
  ASSERT_EQ(LiteRtCreateOpaqueOptions(identifier, payload, payload_deleter,
                                      &opaque_opts),
            kLiteRtStatusOk);
  litert::OpaqueOptions opaque_runtime_options =
      litert::OpaqueOptions::WrapCObject(opaque_opts, litert::OwnHandle::kYes);
  ASSERT_EQ(LiteRtAddOpaqueOptions(jit_compilation_options,
                                   opaque_runtime_options.Release()),
            kLiteRtStatusOk);

  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options));
  LiteRtDestroyOptions(jit_compilation_options);

  // Error reporter should be null (no getter available)

  // Report errors (should be no-op)
  compiled_model->ReportError("This error should be ignored");

  // ClearErrors and GetErrorMessages should fail for none mode
  auto clear_result = compiled_model->ClearErrors();
  EXPECT_FALSE(clear_result);
  EXPECT_EQ(clear_result.Error().Status(), kLiteRtStatusErrorInvalidArgument);

  auto messages_result = compiled_model->GetErrorMessages();
  EXPECT_FALSE(messages_result);
  EXPECT_EQ(messages_result.Error().Status(),
            kLiteRtStatusErrorInvalidArgument);

  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

TEST(CompiledModelTest, ErrorReporterWithMultipleModels) {
  // Test that each model has its own error reporter
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  std::string path = testing::GetTestFilePath(kModelFileName);

  // Create first model with buffer reporter
  LiteRtModel model1;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model1),
            kLiteRtStatusOk);

  LiteRtOptions options1;
  ASSERT_EQ(LiteRtCreateOptions(&options1), kLiteRtStatusOk);
  ASSERT_EQ(
      LiteRtSetOptionsHardwareAccelerators(options1, kLiteRtHwAcceleratorCpu),
      kLiteRtStatusOk);
  LITERT_ASSIGN_OR_ABORT(auto runtime_options1, RuntimeOptions::Create());
  runtime_options1.SetErrorReporterMode(
      LiteRtErrorReporterMode::kLiteRtErrorReporterModeBuffer);
  const char* identifier1;
  void* payload1 = nullptr;
  void (*payload_deleter1)(void*) = nullptr;
  ASSERT_EQ(LrtGetOpaqueRuntimeOptionsData(runtime_options1.Get(), &identifier1,
                                           &payload1, &payload_deleter1),
            kLiteRtStatusOk);
  LiteRtOpaqueOptions opaque_opts1 = nullptr;
  ASSERT_EQ(LiteRtCreateOpaqueOptions(identifier1, payload1, payload_deleter1,
                                      &opaque_opts1),
            kLiteRtStatusOk);
  litert::OpaqueOptions opaque_runtime_options1 =
      litert::OpaqueOptions::WrapCObject(opaque_opts1, litert::OwnHandle::kYes);
  ASSERT_EQ(LiteRtAddOpaqueOptions(options1, opaque_runtime_options1.Release()),
            kLiteRtStatusOk);

  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model1,
      LiteRtCompiledModelT::Create(env_ptr, model1, options1));
  LiteRtDestroyOptions(options1);

  // Create second model with stderr reporter
  LiteRtModel model2;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model2),
            kLiteRtStatusOk);

  LiteRtOptions options2;
  ASSERT_EQ(LiteRtCreateOptions(&options2), kLiteRtStatusOk);
  ASSERT_EQ(
      LiteRtSetOptionsHardwareAccelerators(options2, kLiteRtHwAcceleratorCpu),
      kLiteRtStatusOk);
  LITERT_ASSIGN_OR_ABORT(auto runtime_options2, RuntimeOptions::Create());
  runtime_options2.SetErrorReporterMode(
      LiteRtErrorReporterMode::kLiteRtErrorReporterModeStderr);
  const char* identifier2;
  void* payload2 = nullptr;
  void (*payload_deleter2)(void*) = nullptr;
  ASSERT_EQ(LrtGetOpaqueRuntimeOptionsData(runtime_options2.Get(), &identifier2,
                                           &payload2, &payload_deleter2),
            kLiteRtStatusOk);
  LiteRtOpaqueOptions opaque_opts2 = nullptr;
  ASSERT_EQ(LiteRtCreateOpaqueOptions(identifier2, payload2, payload_deleter2,
                                      &opaque_opts2),
            kLiteRtStatusOk);
  litert::OpaqueOptions opaque_runtime_options2 =
      litert::OpaqueOptions::WrapCObject(opaque_opts2, litert::OwnHandle::kYes);
  ASSERT_EQ(LiteRtAddOpaqueOptions(options2, opaque_runtime_options2.Release()),
            kLiteRtStatusOk);

  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model2,
      LiteRtCompiledModelT::Create(env_ptr, model2, options2));
  LiteRtDestroyOptions(options2);

  // Report errors to both models
  compiled_model1->ReportError("Model 1 error");
  compiled_model2->ReportError("Model 2 error");

  // Model 1 should have buffer functionality
  auto messages1 = compiled_model1->GetErrorMessages();
  ASSERT_TRUE(messages1);
  EXPECT_THAT(*messages1, ::testing::HasSubstr("Model 1 error"));

  // Model 2 should not support buffer operations
  auto messages2 = compiled_model2->GetErrorMessages();
  EXPECT_FALSE(messages2);

  LiteRtDestroyModel(model1);
  LiteRtDestroyModel(model2);
  LiteRtDestroyEnvironment(env_ptr);
}

TEST(CompiledModelTest, ErrorReporterDefaultMode) {
  // Test default error reporter mode when not explicitly set
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  std::string path = testing::GetTestFilePath(kModelFileName);
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
            kLiteRtStatusOk);

  // Create CompiledModel without setting error reporter mode
  LiteRtOptions options;
  ASSERT_EQ(LiteRtCreateOptions(&options), kLiteRtStatusOk);
  ASSERT_EQ(
      LiteRtSetOptionsHardwareAccelerators(options, kLiteRtHwAcceleratorCpu),
      kLiteRtStatusOk);

  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, options));
  LiteRtDestroyOptions(options);

  // Default should be stderr mode
  compiled_model->ReportError("Default mode error");

  // Should not support buffer operations
  auto messages = compiled_model->GetErrorMessages();
  EXPECT_FALSE(messages);

  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

TEST(CompiledModelTest, ErrorReporterWithProfilingEnabled) {
  // Test that error reporter and profiler can coexist, ensure the runtime
  // options are correctly applied.
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  std::string path = testing::GetTestFilePath(kModelFileName);
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
            kLiteRtStatusOk);

  LiteRtOptions options;
  ASSERT_EQ(LiteRtCreateOptions(&options), kLiteRtStatusOk);
  ASSERT_EQ(
      LiteRtSetOptionsHardwareAccelerators(options, kLiteRtHwAcceleratorCpu),
      kLiteRtStatusOk);

  // Enable both profiling and buffer error reporter
  LITERT_ASSIGN_OR_ABORT(auto runtime_options, RuntimeOptions::Create());
  runtime_options.SetEnableProfiling(true);
  runtime_options.SetErrorReporterMode(
      LiteRtErrorReporterMode::kLiteRtErrorReporterModeBuffer);
  const char* identifier;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  ASSERT_EQ(LrtGetOpaqueRuntimeOptionsData(runtime_options.Get(), &identifier,
                                           &payload, &payload_deleter),
            kLiteRtStatusOk);
  LiteRtOpaqueOptions opaque_opts = nullptr;
  ASSERT_EQ(LiteRtCreateOpaqueOptions(identifier, payload, payload_deleter,
                                      &opaque_opts),
            kLiteRtStatusOk);
  litert::OpaqueOptions opaque_runtime_options =
      litert::OpaqueOptions::WrapCObject(opaque_opts, litert::OwnHandle::kYes);
  ASSERT_EQ(LiteRtAddOpaqueOptions(options, opaque_runtime_options.Release()),
            kLiteRtStatusOk);

  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, options));
  LiteRtDestroyOptions(options);

  // Both should work independently
  compiled_model->ReportError("Error with profiling enabled");

  auto messages = compiled_model->GetErrorMessages();
  ASSERT_TRUE(messages);
  EXPECT_THAT(*messages, ::testing::HasSubstr("Error with profiling enabled"));

  // Profiler should also be available
  auto profiler = compiled_model->GetProfiler();
  EXPECT_TRUE(profiler);
  EXPECT_NE(*profiler, nullptr);

  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

TEST(CompiledModelTest, BindExternalWeightBuffer) {
  // This test verifies that an external buffer can be bound to a weight tensor
  // using the runtime options.

  // Environment setup.
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  // Create LiteRtModel.
  std::string path = testing::GetTestFilePath(kModelFileName);
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
            kLiteRtStatusOk);
  std::string signature_key = std::string(model->Signatures()[0]->Key());

  // Define the external weight buffer. The values should be added to the input.
  alignas(LITERT_HOST_MEMORY_BUFFER_ALIGNMENT) float kWeightTensor[] = {1.0f,
                                                                        2.0f};

  // Create the tensor binding structure.
  LiteRtExternalTensorBinding weight_binding = {
      .signature_name = "",
      .tensor_name = "arg1",
      .data = kWeightTensor,
      .size_bytes = sizeof(kWeightTensor),
  };

  // Create CompiledModel with options that include the external binding.
  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorCpu),
            kLiteRtStatusOk);
  // Add the binding to the options.
  reinterpret_cast<LiteRtOptionsT*>(jit_compilation_options)
      ->external_tensor_bindings.push_back(weight_binding);

  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options));
  LiteRtDestroyOptions(jit_compilation_options);

  auto cc_env = litert::Environment::WrapCObject(env_ptr, OwnHandle::kNo);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto input_buffer,
      TensorBuffer::CreateManaged(
          cc_env, TensorBufferType::kHostMemory,
          RankedTensorType(ElementType::Float32, Layout(Dimensions({2}))),
          2 * sizeof(float)));
  // The model has two inputs: "input" and "weight". We only provide the buffer
  // for "input". The "weight" buffer is bound externally.
  std::vector<LiteRtTensorBuffer> input_buffers;
  input_buffers.push_back(std::move(input_buffer.Get()));
  input_buffers.push_back(nullptr);  // The weight buffer is bound externally.

  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<LiteRtTensorBuffer> output_buffers,
      CreateOutputBuffersFromRequirements(
          env_ptr, *model, litert::kDefaultSignatureKey, *compiled_model));
  ASSERT_EQ(output_buffers.size(), 1);

  // Provide data for the non-weight input tensor.
  std::vector<float> input_data = {5.0f, 6.0f};
  // The first input is the data input.
  input_buffer.Write<float>(absl::MakeConstSpan(input_data));

  // Execute model.
  bool async = false;
  // We only need to pass the buffer for the "input" tensor. The "weight" tensor
  // is already bound.
  LITERT_ASSERT_OK(
      compiled_model->Run(signature_key, input_buffers, output_buffers, async));

  // Check model output.
  {
    void* host_mem_addr;
    ASSERT_EQ(LiteRtLockTensorBuffer(output_buffers[0], &host_mem_addr,
                                     kLiteRtTensorBufferLockModeRead),
              kLiteRtStatusOk);
    absl::Span<const float> output =
        absl::MakeSpan(static_cast<const float*>(host_mem_addr), 2);
    std::vector<float> expected_output = {6.0f, 8.0f};  // input_data + weights
    EXPECT_THAT(output, Pointwise(FloatNear(1e-5), expected_output));
    ASSERT_EQ(LiteRtUnlockTensorBuffer(output_buffers[0]), kLiteRtStatusOk);
  }

  // Cleanup.
  for (auto& input_buffer : input_buffers) {
    if (input_buffer != nullptr) {
      LiteRtDestroyTensorBuffer(input_buffer);
    }
  }
  for (auto& output_buffer : output_buffers) {
    LiteRtDestroyTensorBuffer(output_buffer);
  }

  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

TEST(CompiledModelTest, NonExternalModelKeepsWeightLoaderNull) {
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  std::string path = testing::GetTestFilePath(kModelFileName);
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
            kLiteRtStatusOk);

  LiteRtOptions options;
  ASSERT_EQ(LiteRtCreateOptions(&options), kLiteRtStatusOk);
  ASSERT_EQ(
      LiteRtSetOptionsHardwareAccelerators(options, kLiteRtHwAcceleratorCpu),
      kLiteRtStatusOk);
  auto* options_impl = reinterpret_cast<LiteRtOptionsT*>(options);
  ASSERT_NE(options_impl, nullptr);

  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, options));
  EXPECT_EQ(options_impl->weight_loader, nullptr);

  LiteRtDestroyOptions(options);
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

#if !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)
// Returns a copy of `simple_model.tflite` whose second input (`arg1`) is
// converted into a constant tensor backed by external buffer 1 in group 1
// (`external_weight_path`).
//
// The returned buffer must outlive any LiteRtModel created from it.
Expected<flatbuffers::DetachedBuffer> BuildSimpleModelWithExternalWeight(
    absl::string_view external_weight_path) {
  std::ifstream input_file(testing::GetTestFilePath(kModelFileName),
                           std::ios::binary);
  if (!input_file.is_open()) {
    return Unexpected(kLiteRtStatusErrorNotFound,
                      "Failed to open simple_model.tflite");
  }
  const std::string original_model((std::istreambuf_iterator<char>(input_file)),
                                   std::istreambuf_iterator<char>());

  std::unique_ptr<tflite::ModelT> tfl_model =
      tflite::UnPackModel(original_model.data());
  if (tfl_model == nullptr || tfl_model->subgraphs.size() != 1 ||
      tfl_model->subgraphs[0]->inputs.size() != 2) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Expected one subgraph with two inputs");
  }
  tflite::SubGraphT& subgraph = *tfl_model->subgraphs[0];
  const int32_t weight_tensor_idx = subgraph.inputs[1];
  if (weight_tensor_idx < 0 ||
      static_cast<size_t>(weight_tensor_idx) >= subgraph.tensors.size() ||
      subgraph.tensors[weight_tensor_idx] == nullptr) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Invalid weight tensor index");
  }
  subgraph.inputs.pop_back();
  for (auto& sig : tfl_model->signature_defs) {
    if (sig == nullptr) {
      continue;
    }
    auto& sig_inputs = sig->inputs;
    for (auto it = sig_inputs.begin(); it != sig_inputs.end();) {
      if (*it != nullptr &&
          (*it)->tensor_index == static_cast<uint32_t>(weight_tensor_idx)) {
        it = sig_inputs.erase(it);
      } else {
        ++it;
      }
    }
  }

  tflite::TensorT& weight_tensor = *subgraph.tensors[weight_tensor_idx];
  weight_tensor.buffer = 0;
  weight_tensor.external_buffer = 1;

  auto group0 = std::make_unique<tflite::ExternalBufferGroupT>();
  group0->name = "";
  auto group1 = std::make_unique<tflite::ExternalBufferGroupT>();
  group1->name = std::string(external_weight_path);
  tfl_model->external_buffer_groups.push_back(std::move(group0));
  tfl_model->external_buffer_groups.push_back(std::move(group1));

  auto ext_buf = std::make_unique<tflite::ExternalBufferT>();
  ext_buf->id = 1;
  ext_buf->group = 1;
  ext_buf->offset = 0;
  ext_buf->length = 2 * sizeof(float);
  tfl_model->external_buffers.push_back(std::move(ext_buf));

  flatbuffers::FlatBufferBuilder builder;
  tflite::FinishModelBuffer(builder,
                            tflite::Model::Pack(builder, tfl_model.get()));
  return builder.Release();
}

Expected<std::string> WriteExternalWeightFile(
    const testing::UniqueTestDirectory& temp_dir,
    absl::Span<const float> weights) {
  std::string weights_path =
      absl::StrCat(temp_dir.Str(), "/external_weights.bin");
  const size_t weights_bytes = weights.size() * sizeof(float);
  std::ofstream weights_file(weights_path, std::ios::binary | std::ios::trunc);
  if (!weights_file.is_open()) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "Failed to open external weights file for writing");
  }
  weights_file.write(reinterpret_cast<const char*>(weights.data()),
                     static_cast<std::streamsize>(weights_bytes));
  if (weights_bytes < LITERT_HOST_MEMORY_BUFFER_ALIGNMENT) {
    const std::vector<char> padding(
        LITERT_HOST_MEMORY_BUFFER_ALIGNMENT - weights_bytes, 0);
    weights_file.write(padding.data(),
                       static_cast<std::streamsize>(padding.size()));
  }
  if (!weights_file.good()) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "Failed to write external weights file");
  }
  return weights_path;
}

struct WeightLoaderCapture {
  bool delegate_created = false;
  weight_loader::WeightLoader* observed_weight_loader = nullptr;
  LiteRtStatus create_delegate_status = kLiteRtStatusOk;

  static LiteRtStatus GetName(LiteRtAcceleratorConst accelerator,
                              const char** name) {
    *name = "WeightLoaderCaptureAccelerator";
    return kLiteRtStatusOk;
  }

  static LiteRtStatus GetVersion(LiteRtAcceleratorConst accelerator,
                                 LiteRtApiVersion* version) {
    *version = {1, 0, 0};
    return kLiteRtStatusOk;
  }

  static LiteRtStatus GetHardwareSupport(
      LiteRtAcceleratorConst accelerator,
      LiteRtHwAcceleratorSet* supported_hardware) {
    *supported_hardware = kLiteRtHwAcceleratorCpu;
    return kLiteRtStatusOk;
  }

  static LiteRtStatus CreateDelegate(LiteRtRuntimeContext* runtime_context,
                                     LiteRtEnvironment env,
                                     LiteRtAcceleratorConst accelerator,
                                     LiteRtOptions options,
                                     LiteRtDelegateWrapper* delegate) {
    auto* capture = static_cast<WeightLoaderCapture*>(accelerator->data);
    capture->delegate_created = true;
    capture->observed_weight_loader = options->weight_loader;
    *delegate = nullptr;
    return capture->create_delegate_status;
  }
};

void RegisterWeightLoaderCaptureAccelerator(LiteRtEnvironment env,
                                            WeightLoaderCapture* capture) {
  LiteRtAccelerator accelerator = nullptr;
  ASSERT_EQ(LiteRtCreateAccelerator(&accelerator), kLiteRtStatusOk);
  ASSERT_EQ(
      LiteRtSetAcceleratorGetName(accelerator, WeightLoaderCapture::GetName),
      kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetAcceleratorGetVersion(accelerator,
                                           WeightLoaderCapture::GetVersion),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetAcceleratorGetHardwareSupport(
                accelerator, WeightLoaderCapture::GetHardwareSupport),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetDelegateFunction(accelerator,
                                      WeightLoaderCapture::CreateDelegate),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtRegisterAccelerator(env, accelerator, capture,
                                      /*ReleaseData=*/nullptr),
            kLiteRtStatusOk);
}

TEST(CompiledModelTest, ExternalWeightModelRestoresWeightLoaderOnOptionsReuse) {
  LITERT_ASSERT_OK_AND_ASSIGN(testing::UniqueTestDirectory temp_dir,
                              testing::UniqueTestDirectory::Create());
  const std::array<float, 2> kExternalWeights = {10.0f, 20.0f};
  LITERT_ASSERT_OK_AND_ASSIGN(
      std::string weights_path,
      WriteExternalWeightFile(temp_dir, absl::MakeConstSpan(kExternalWeights)));
  LITERT_ASSERT_OK_AND_ASSIGN(flatbuffers::DetachedBuffer model_buffer,
                              BuildSimpleModelWithExternalWeight(weights_path));

  WeightLoaderCapture capture;
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();
  RegisterWeightLoaderCaptureAccelerator(env_ptr, &capture);

  LiteRtModel model = nullptr;
  ASSERT_EQ(LiteRtCreateModelFromBuffer(env_ptr, model_buffer.data(),
                                        model_buffer.size(), &model),
            kLiteRtStatusOk);

  LiteRtOptions options = nullptr;
  ASSERT_EQ(LiteRtCreateOptions(&options), kLiteRtStatusOk);
  ASSERT_EQ(
      LiteRtSetOptionsHardwareAccelerators(options, kLiteRtHwAcceleratorCpu),
      kLiteRtStatusOk);
  auto* options_impl = reinterpret_cast<LiteRtOptionsT*>(options);
  ASSERT_NE(options_impl, nullptr);
  ASSERT_EQ(options_impl->weight_loader, nullptr);

  // First compilation creates an owned WeightLoader, exposes it to delegates,
  // and must restore `options->weight_loader` to nullptr before returning.
  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model_1,
      LiteRtCompiledModelT::Create(env_ptr, model, options));
  EXPECT_TRUE(capture.delegate_created);
  EXPECT_NE(capture.observed_weight_loader, nullptr);
  EXPECT_EQ(options_impl->weight_loader, nullptr);

  // Destroy the first compiled model (freeing its owned WeightLoader), then
  // reuse the same `options` to compile a second model.
  compiled_model_1.reset();
  capture.delegate_created = false;
  capture.observed_weight_loader = nullptr;

  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model_2,
      LiteRtCompiledModelT::Create(env_ptr, model, options));
  EXPECT_TRUE(capture.delegate_created);
  EXPECT_NE(capture.observed_weight_loader, nullptr);
  EXPECT_EQ(options_impl->weight_loader, nullptr);

  // Execute the second compiled model to confirm external weights loaded
  // cleanly after options reuse.
  const std::string signature_key(model->Signatures()[0]->Key());
  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<LiteRtTensorBuffer> input_buffers,
      CreateInputBuffersFromRequirements(env_ptr, *model, signature_key,
                                         *compiled_model_2));
  ASSERT_EQ(input_buffers.size(), 1);
  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<LiteRtTensorBuffer> output_buffers,
      CreateOutputBuffersFromRequirements(env_ptr, *model, signature_key,
                                          *compiled_model_2));
  ASSERT_EQ(output_buffers.size(), 1);

  {
    TensorBuffer input_buffer =
        TensorBuffer::WrapCObject(input_buffers[0], OwnHandle::kNo);
    const std::array<float, 2> kInputData = {1.0f, 2.0f};
    LITERT_ASSERT_OK(
        input_buffer.Write<float>(absl::MakeConstSpan(kInputData)));
  }

  bool async = false;
  LITERT_ASSERT_OK(compiled_model_2->Run(signature_key, input_buffers,
                                         output_buffers, async));

  {
    void* host_mem_addr = nullptr;
    ASSERT_EQ(LiteRtLockTensorBuffer(output_buffers[0], &host_mem_addr,
                                     kLiteRtTensorBufferLockModeRead),
              kLiteRtStatusOk);
    absl::Span<const float> output =
        absl::MakeSpan(static_cast<const float*>(host_mem_addr), 2);
    const std::array<float, 2> kExpectedOutput = {11.0f, 22.0f};
    EXPECT_THAT(output, Pointwise(FloatNear(1e-5), kExpectedOutput));
    ASSERT_EQ(LiteRtUnlockTensorBuffer(output_buffers[0]), kLiteRtStatusOk);
  }

  for (auto& input_buffer : input_buffers) {
    LiteRtDestroyTensorBuffer(input_buffer);
  }
  for (auto& output_buffer : output_buffers) {
    LiteRtDestroyTensorBuffer(output_buffer);
  }
  compiled_model_2.reset();
  LiteRtDestroyOptions(options);
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

TEST(CompiledModelTest, ExternalWeightModelRestoresWeightLoaderOnCreateError) {
  LITERT_ASSERT_OK_AND_ASSIGN(testing::UniqueTestDirectory temp_dir,
                              testing::UniqueTestDirectory::Create());
  const std::array<float, 2> kExternalWeights = {10.0f, 20.0f};
  LITERT_ASSERT_OK_AND_ASSIGN(
      std::string weights_path,
      WriteExternalWeightFile(temp_dir, absl::MakeConstSpan(kExternalWeights)));
  LITERT_ASSERT_OK_AND_ASSIGN(flatbuffers::DetachedBuffer model_buffer,
                              BuildSimpleModelWithExternalWeight(weights_path));

  WeightLoaderCapture capture;
  capture.create_delegate_status = kLiteRtStatusErrorRuntimeFailure;
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();
  RegisterWeightLoaderCaptureAccelerator(env_ptr, &capture);

  LiteRtModel model = nullptr;
  ASSERT_EQ(LiteRtCreateModelFromBuffer(env_ptr, model_buffer.data(),
                                        model_buffer.size(), &model),
            kLiteRtStatusOk);

  LiteRtOptions options = nullptr;
  ASSERT_EQ(LiteRtCreateOptions(&options), kLiteRtStatusOk);
  ASSERT_EQ(
      LiteRtSetOptionsHardwareAccelerators(options, kLiteRtHwAcceleratorCpu),
      kLiteRtStatusOk);
  auto* options_impl = reinterpret_cast<LiteRtOptionsT*>(options);
  ASSERT_NE(options_impl, nullptr);
  ASSERT_EQ(options_impl->weight_loader, nullptr);

  EXPECT_THAT(LiteRtCompiledModelT::Create(env_ptr, model, options),
              IsError(kLiteRtStatusErrorRuntimeFailure));
  EXPECT_TRUE(capture.delegate_created);
  EXPECT_NE(capture.observed_weight_loader, nullptr);
  EXPECT_EQ(options_impl->weight_loader, nullptr);

  LiteRtDestroyOptions(options);
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

TEST(CompiledModelTest, ExternalWeightModelPreservesCallerWeightLoader) {
  LITERT_ASSERT_OK_AND_ASSIGN(testing::UniqueTestDirectory temp_dir,
                              testing::UniqueTestDirectory::Create());
  const std::array<float, 2> kExternalWeights = {10.0f, 20.0f};
  LITERT_ASSERT_OK_AND_ASSIGN(
      std::string weights_path,
      WriteExternalWeightFile(temp_dir, absl::MakeConstSpan(kExternalWeights)));
  LITERT_ASSERT_OK_AND_ASSIGN(flatbuffers::DetachedBuffer model_buffer,
                              BuildSimpleModelWithExternalWeight(weights_path));

  WeightLoaderCapture capture;
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();
  RegisterWeightLoaderCaptureAccelerator(env_ptr, &capture);

  LiteRtModel model = nullptr;
  ASSERT_EQ(LiteRtCreateModelFromBuffer(env_ptr, model_buffer.data(),
                                        model_buffer.size(), &model),
            kLiteRtStatusOk);

  LiteRtOptions options = nullptr;
  ASSERT_EQ(LiteRtCreateOptions(&options), kLiteRtStatusOk);
  ASSERT_EQ(
      LiteRtSetOptionsHardwareAccelerators(options, kLiteRtHwAcceleratorCpu),
      kLiteRtStatusOk);
  auto* options_impl = reinterpret_cast<LiteRtOptionsT*>(options);
  ASSERT_NE(options_impl, nullptr);

  // Create a first compiled model solely to obtain a live WeightLoader whose
  // lifetime we control for the subsequent compilations.
  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr weight_loader_owner,
      LiteRtCompiledModelT::Create(env_ptr, model, options));
  ASSERT_TRUE(capture.delegate_created);
  weight_loader::WeightLoader* const caller_weight_loader =
      capture.observed_weight_loader;
  ASSERT_NE(caller_weight_loader, nullptr);
  ASSERT_EQ(options_impl->weight_loader, nullptr);

  // Provide the caller-supplied WeightLoader on `options` and verify Create()
  // uses it and preserves it upon returning.
  options_impl->weight_loader = caller_weight_loader;
  capture.delegate_created = false;
  capture.observed_weight_loader = nullptr;

  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, options));
  EXPECT_TRUE(capture.delegate_created);
  EXPECT_EQ(capture.observed_weight_loader, caller_weight_loader);
  EXPECT_EQ(options_impl->weight_loader, caller_weight_loader);

  // Verify the caller-supplied WeightLoader is also preserved on error exit.
  capture.delegate_created = false;
  capture.observed_weight_loader = nullptr;
  capture.create_delegate_status = kLiteRtStatusErrorRuntimeFailure;
  EXPECT_THAT(LiteRtCompiledModelT::Create(env_ptr, model, options),
              IsError(kLiteRtStatusErrorRuntimeFailure));
  EXPECT_TRUE(capture.delegate_created);
  EXPECT_EQ(capture.observed_weight_loader, caller_weight_loader);
  EXPECT_EQ(options_impl->weight_loader, caller_weight_loader);

  compiled_model.reset();
  options_impl->weight_loader = nullptr;
  weight_loader_owner.reset();
  LiteRtDestroyOptions(options);
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}
#endif  // !defined(LITERT_DISABLE_EXTERNAL_WEIGHTS)

TEST(CompiledModelTest, GetInterpreter) {
  // Environment setup.
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  // Create LiteRtModel and check signatures.
  std::string path = testing::GetTestFilePath(kModelFileName);
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
            kLiteRtStatusOk);

  // Create CompiledModel with options.
  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorCpu),
            kLiteRtStatusOk);
  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options));
  LiteRtDestroyOptions(jit_compilation_options);
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);

  LITERT_ASSERT_OK_AND_ASSIGN(tflite::Interpreter * interpreter,
                              GetInterpreter(compiled_model.get()));
  EXPECT_NE(interpreter, nullptr);
}

// A model loaded from a file is a read-only file-backed mmap, so the buffer
// context must advertise kLiteRtModelAllocationTypeFileBackedMmap to delegates.
TEST(CompiledModelTest, ModelFromFileReportsFileBackedMmapAllocationType) {
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  std::string path = testing::GetTestFilePath(kModelFileName);
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
            kLiteRtStatusOk);

  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorCpu),
            kLiteRtStatusOk);
  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options));

  ASSERT_NE(compiled_model->GetBufferContext(), nullptr);
  const LiteRtModelAllocationType expected_allocation_type =
      tflite::MMAPAllocation::IsSupported()
          ? kLiteRtModelAllocationTypeFileBackedMmap
          : kLiteRtModelAllocationTypeHostMemory;
  EXPECT_EQ(compiled_model->GetBufferContext()->GetModelAllocationType(),
            expected_allocation_type);

  compiled_model.reset();
  LiteRtDestroyOptions(jit_compilation_options);
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

// A model loaded from a caller-owned buffer is not known to be file-backed, so
// the buffer context must advertise kLiteRtModelAllocationTypeHostMemory: a
// vendor must never madvise(MADV_DONTNEED) this memory.
TEST(CompiledModelTest, ModelFromBufferReportsHostMemoryAllocationType) {
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  // Read the model into a heap buffer. `model_buffer` must stay alive until the
  // model is destroyed.
  std::string path = testing::GetTestFilePath(kModelFileName);
  std::ifstream file(path, std::ios::binary);
  ASSERT_TRUE(file.is_open());
  std::vector<char> model_buffer((std::istreambuf_iterator<char>(file)),
                                 std::istreambuf_iterator<char>());
  ASSERT_FALSE(model_buffer.empty());

  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromBuffer(env_ptr, model_buffer.data(),
                                        model_buffer.size(), &model),
            kLiteRtStatusOk);

  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorCpu),
            kLiteRtStatusOk);
  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options));

  ASSERT_NE(compiled_model->GetBufferContext(), nullptr);
  EXPECT_EQ(compiled_model->GetBufferContext()->GetModelAllocationType(),
            kLiteRtModelAllocationTypeHostMemory);

  compiled_model.reset();
  LiteRtDestroyOptions(jit_compilation_options);
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

#if !defined(_WIN32)
// A model loaded from a file descriptor is also a read-only file-backed mmap,
// so the buffer context must advertise
// kLiteRtModelAllocationTypeFileBackedMmap.
TEST(CompiledModelTest, ModelFromFdReportsFileBackedMmapAllocationType) {
  if (!tflite::MMAPAllocation::IsSupported()) {
    GTEST_SKIP() << "MMAPAllocation is not supported";
  }

  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  std::string path = testing::GetTestFilePath(kModelFileName);
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  ASSERT_TRUE(file.is_open());
  const size_t file_size = static_cast<size_t>(file.tellg());
  ASSERT_GT(file_size, 0u);

  const int fd = open(path.c_str(), O_RDONLY);
  ASSERT_GE(fd, 0);

  LiteRtModel model;
  ASSERT_EQ(
      LiteRtCreateModelFromFd(env_ptr, fd, /*offset=*/0, file_size, &model),
      kLiteRtStatusOk);
  close(fd);

  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorCpu),
            kLiteRtStatusOk);
  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options));

  ASSERT_NE(compiled_model->GetBufferContext(), nullptr);
  EXPECT_EQ(compiled_model->GetBufferContext()->GetModelAllocationType(),
            kLiteRtModelAllocationTypeFileBackedMmap);

  compiled_model.reset();
  LiteRtDestroyOptions(jit_compilation_options);
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}
#endif  // !defined(_WIN32)

TEST(CompiledModelTest, GetOutputTensorShapes) {
  // Environment setup.
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  // Create LiteRtModel and check signatures.
  std::string path = testing::GetTestFilePath(kModelFileName);
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
            kLiteRtStatusOk);

  // Create CompiledModel with options.
  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorCpu),
            kLiteRtStatusOk);
  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options));

  std::vector<LiteRtLayout> output_layouts(1);
  auto output_tensor_shapes = absl::MakeSpan(output_layouts);
  LITERT_ASSERT_OK(compiled_model->GetOutputTensorShapes(
      litert::kDefaultSignatureKey, output_tensor_shapes));
  ASSERT_EQ(output_tensor_shapes.size(), 1);
  // The output tensor shape is [[2]]
  EXPECT_EQ(output_tensor_shapes[0].rank, 1);
  EXPECT_EQ(output_tensor_shapes[0].dimensions[0], 2);

  LiteRtDestroyOptions(jit_compilation_options);
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

// Returns a copy of `simple_model.tflite` whose output tensor has no shape
// recorded in the flatbuffer.
//
// Why this model exists: some models declare outputs without a shape (rank 0)
// and rely on an op to compute the real output shape in its Prepare() step,
// which only runs when tensors are allocated. Clearing the output shape of the
// simple ADD model reproduces that situation with a CPU-only model: the
// flatbuffer declares rank 0, while ADD's Prepare() resizes the output to the
// [2] shape of its inputs.
//
// The returned buffer must outlive any LiteRtModel created from it.
Expected<flatbuffers::DetachedBuffer> BuildSimpleModelWithShapelessOutput() {
  // Read the original model bytes.
  std::ifstream input_file(testing::GetTestFilePath(kModelFileName),
                           std::ios::binary);
  if (!input_file.is_open()) {
    return Unexpected(kLiteRtStatusErrorNotFound,
                      "Failed to open simple_model.tflite");
  }
  const std::string original_model((std::istreambuf_iterator<char>(input_file)),
                                   std::istreambuf_iterator<char>());

  // Unpack into the mutable object API so the output tensor can be edited.
  std::unique_ptr<tflite::ModelT> tfl_model =
      tflite::UnPackModel(original_model.data());
  if (tfl_model == nullptr || tfl_model->subgraphs.size() != 1 ||
      tfl_model->subgraphs[0]->outputs.size() != 1) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Expected one subgraph with one output");
  }
  tflite::SubGraphT& subgraph = *tfl_model->subgraphs[0];

  // Drop the statically known output shape, leaving a rank-0 declaration.
  tflite::TensorT& output_tensor = *subgraph.tensors[subgraph.outputs[0]];
  output_tensor.shape.clear();
  output_tensor.shape_signature.clear();

  // Serialize the edited model into a buffer owned by the caller.
  flatbuffers::FlatBufferBuilder builder;
  tflite::FinishModelBuffer(builder,
                            tflite::Model::Pack(builder, tfl_model.get()));
  return builder.Release();
}

// Tests that querying output shapes before the first Run() only allocates
// tensors when `update_allocation=true`: a shapeless (rank-0) output returns
// its declared rank-0 shape when `update_allocation=false` and the runtime [2]
// shape populated by ADD's Prepare() when `update_allocation=true`.
TEST(CompiledModelTest, OutputShapesBeforeFirstRunReflectRuntimeShapes) {
  // Environment setup.
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  // Create LiteRtModel from simple_model.tflite with its output shape removed.
  // `model_buffer` must stay alive until the model is destroyed.
  LITERT_ASSERT_OK_AND_ASSIGN(flatbuffers::DetachedBuffer model_buffer,
                              BuildSimpleModelWithShapelessOutput());
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromBuffer(env_ptr, model_buffer.data(),
                                        model_buffer.size(), &model),
            kLiteRtStatusOk);

  // Create CompiledModel on CPU.
  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorCpu),
            kLiteRtStatusOk);
  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options));

  // Without `update_allocation`, never-allocated signatures return the
  // serialized rank-0 shape without triggering AllocateTensors().
  std::vector<LiteRtLayout> output_layouts(1);
  absl::Span<LiteRtLayout> output_layouts_span = absl::MakeSpan(output_layouts);
  LITERT_ASSERT_OK(compiled_model->GetOutputTensorShapes(
      litert::kDefaultSignatureKey, output_layouts_span,
      /*update_allocation=*/false));
  EXPECT_EQ(output_layouts[0].rank, 0);

  // Requesting `update_allocation=true` runs AllocateTensors() and reports the
  // runtime [2] shape.
  LITERT_ASSERT_OK(compiled_model->GetOutputTensorShapes(
      litert::kDefaultSignatureKey, output_layouts_span,
      /*update_allocation=*/true));
  ASSERT_EQ(output_layouts[0].rank, 1);
  EXPECT_EQ(output_layouts[0].dimensions[0], 2);

  compiled_model.reset();
  LiteRtDestroyOptions(jit_compilation_options);
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

Expected<LiteRtOptions> CreateCpuOptionsWithProfiling() {
  LiteRtOptions options = nullptr;
  LITERT_RETURN_IF_ERROR(LiteRtCreateOptions(&options));
  LITERT_RETURN_IF_ERROR(
      LiteRtSetOptionsHardwareAccelerators(options, kLiteRtHwAcceleratorCpu));
  LITERT_ASSIGN_OR_RETURN(RuntimeOptions runtime_options,
                          RuntimeOptions::Create());
  runtime_options.SetEnableProfiling(/*enabled=*/true);
  const char* identifier = nullptr;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  LITERT_RETURN_IF_ERROR(LrtGetOpaqueRuntimeOptionsData(
      runtime_options.Get(), &identifier, &payload, &payload_deleter));
  LiteRtOpaqueOptions opaque_opts = nullptr;
  LITERT_RETURN_IF_ERROR(LiteRtCreateOpaqueOptions(
      identifier, payload, payload_deleter, &opaque_opts));
  litert::OpaqueOptions opaque_runtime_options =
      litert::OpaqueOptions::WrapCObject(opaque_opts, litert::OwnHandle::kYes);
  LITERT_RETURN_IF_ERROR(
      LiteRtAddOpaqueOptions(options, opaque_runtime_options.Release()));
  return options;
}

// Tests that querying output shapes before the first Run() skips eager
// AllocateTensors() when all outputs already have static non-rank-0 shapes,
// while still honoring an explicit `update_allocation=true` request.
TEST(CompiledModelTest, StaticOutputShapesBeforeFirstRunSkipAllocation) {
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* const env_ptr = env.release();

  const std::string path = testing::GetTestFilePath(kModelFileName);
  LiteRtModel model = nullptr;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
            kLiteRtStatusOk);

  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtOptions jit_compilation_options,
                              CreateCpuOptionsWithProfiling());
  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options));

  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtProfiler profiler,
                              compiled_model->GetProfiler());
  ASSERT_EQ(LiteRtStartProfiler(profiler), kLiteRtStatusOk);

  std::vector<LiteRtLayout> output_layouts(1);
  absl::Span<LiteRtLayout> output_layouts_span = absl::MakeSpan(output_layouts);
  LITERT_ASSERT_OK(compiled_model->GetOutputTensorShapes(
      litert::kDefaultSignatureKey, output_layouts_span,
      /*update_allocation=*/false));
  ASSERT_EQ(output_layouts[0].rank, 1);
  EXPECT_EQ(output_layouts[0].dimensions[0], 2);
  EXPECT_EQ(profiler->GetNumEvents(), 0);

  LITERT_ASSERT_OK(compiled_model->GetOutputTensorShapes(
      litert::kDefaultSignatureKey, output_layouts_span,
      /*update_allocation=*/true));
  EXPECT_GT(profiler->GetNumEvents(), 0);

  ASSERT_EQ(LiteRtStopProfiler(profiler), kLiteRtStatusOk);
  compiled_model.reset();
  LiteRtDestroyOptions(jit_compilation_options);
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

TEST(CompiledModelTest, CheckResize) {
  constexpr absl::string_view kSimpleAddDynamicShapeModel =
      "simple_add_dynamic_shape.tflite";

  // Environment setup.
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  // Create LiteRtModel and check signatures.
  std::string path = testing::GetTestFilePath(kSimpleAddDynamicShapeModel);
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
            kLiteRtStatusOk);

  // Create CompiledModel with options.
  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorCpu),
            kLiteRtStatusOk);
  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options));

  LITERT_ASSERT_OK_AND_ASSIGN(auto interp,
                              GetInterpreter(compiled_model.get()));
  auto input_tensor0 = interp->input_tensor(0);
  auto input_tensor1 = interp->input_tensor(1);
  {
    // Check that the input tensors need resize with {2, 128, 4}.
    LITERT_ASSERT_OK_AND_ASSIGN(
        bool input0_need_resize,
        InputTensorNeedsResize(compiled_model.get(), input_tensor0,
                               {2, 128, 4}));
    LITERT_ASSERT_OK_AND_ASSIGN(
        bool input1_need_resize,
        InputTensorNeedsResize(compiled_model.get(), input_tensor1,
                               {2, 128, 4}));
    EXPECT_TRUE(input0_need_resize);
    EXPECT_TRUE(input1_need_resize);
  }
  {
    // Check that the input tensors don't need resize with {1, 128, 4}.
    LITERT_ASSERT_OK_AND_ASSIGN(
        bool input0_need_resize,
        InputTensorNeedsResize(compiled_model.get(), input_tensor0,
                               {1, 128, 4}));
    LITERT_ASSERT_OK_AND_ASSIGN(
        bool input1_need_resize,
        InputTensorNeedsResize(compiled_model.get(), input_tensor1,
                               {1, 128, 4}));
    EXPECT_FALSE(input0_need_resize);
    EXPECT_FALSE(input1_need_resize);
  }

  // Check output tensor shape.
  std::vector<LiteRtLayout> output_layouts(1);
  auto output_tensor_shapes = absl::MakeSpan(output_layouts);
  LITERT_ASSERT_OK(compiled_model->GetOutputTensorShapes(
      litert::kDefaultSignatureKey, output_tensor_shapes));
  ASSERT_EQ(output_tensor_shapes.size(), 1);
  // The output tensor shape is [1, 128, 4]
  EXPECT_EQ(output_tensor_shapes[0].rank, 3);
  EXPECT_EQ(output_tensor_shapes[0].dimensions[0], 1);
  EXPECT_EQ(output_tensor_shapes[0].dimensions[1], 128);
  EXPECT_EQ(output_tensor_shapes[0].dimensions[2], 4);
  LiteRtDestroyOptions(jit_compilation_options);
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

TEST(CompiledModelTest, CheckResizeFail) {
  // Environment setup.
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  // Create LiteRtModel and check signatures.
  std::string path = testing::GetTestFilePath(kModelFileName);
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
            kLiteRtStatusOk);

  // Create CompiledModel with options.
  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorCpu),
            kLiteRtStatusOk);
  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options));

  LITERT_ASSERT_OK_AND_ASSIGN(auto interp,
                              GetInterpreter(compiled_model.get()));
  auto input_tensor0 = interp->input_tensor(0);
  auto input_tensor1 = interp->input_tensor(1);
  // Check that the input tensors need resize with {2, 128, 4}.
  // The input tensor has static dimensions, so the resize should fail.
  EXPECT_THAT(
      InputTensorNeedsResize(compiled_model.get(), input_tensor0, {2, 128, 4}),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      InputTensorNeedsResize(compiled_model.get(), input_tensor1, {2, 128, 4}),
      IsError(kLiteRtStatusErrorInvalidArgument));

  LiteRtDestroyOptions(jit_compilation_options);
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

TEST(CompiledModelTest, DynamicResizeWithCustomAllocationsSimple) {
  constexpr absl::string_view kSimpleAddDynamicShapeModel =
      "simple_add_dynamic_shape.tflite";

  // Environment setup.
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  // Create LiteRtModel and check signatures.
  std::string path = testing::GetTestFilePath(kSimpleAddDynamicShapeModel);
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
            kLiteRtStatusOk);

  absl::Span<LiteRtSignature> signatures = model->Signatures();
  ASSERT_EQ(signatures.size(), 1);
  absl::string_view signature_key = signatures[0]->Key();
  EXPECT_EQ(signature_key, litert::kDefaultSignatureKey);

  const std::vector<std::string>& input_names = signatures[0]->InputNames();
  EXPECT_THAT(input_names, ElementsAre("arg0", "arg1"));

  LITERT_ASSERT_OK_AND_ASSIGN(const LiteRtSignatureT& signature,
                              model->FindSignature(signature_key));
  const LiteRtSubgraphT& subgraph = signature.GetSubgraph();
  const LiteRtTensorT& tensor0 = *subgraph.Inputs()[0];
  const LiteRtTensorT& tensor1 = *subgraph.Inputs()[1];
  const LiteRtTensorT& tensor_out = *subgraph.Outputs()[0];

  // Create CompiledModel with options.
  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorCpu),
            kLiteRtStatusOk);
  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options));

  // 1. Resize to Shape A: {1, 128, 4}
  std::vector<int> shape_a = {1, 128, 4};
  for (size_t i = 0; i < input_names.size(); ++i) {
    auto resize = compiled_model->ResizeInputTensor(
        /*signature_index=*/0, /*input_index=*/i, shape_a);
    ASSERT_TRUE(resize.HasValue()) << resize.Error().Message();
  }

  // 2. Create and Run with Shape A
  LiteRtRankedTensorType type_a_0 = tensor0.Type().second.ranked_tensor_type;
  type_a_0.layout.dimensions[0] = 1;
  type_a_0.layout.dimensions[1] = 128;
  type_a_0.layout.dimensions[2] = 4;
  type_a_0.layout.rank = 3;

  LiteRtRankedTensorType type_a_1 = tensor1.Type().second.ranked_tensor_type;
  type_a_1.layout.dimensions[0] = 1;
  type_a_1.layout.dimensions[1] = 128;
  type_a_1.layout.dimensions[2] = 4;
  type_a_1.layout.rank = 3;

  LiteRtRankedTensorType type_out_a =
      tensor_out.Type().second.ranked_tensor_type;
  type_out_a.layout.dimensions[0] = 1;
  type_out_a.layout.dimensions[1] = 128;
  type_out_a.layout.dimensions[2] = 4;
  type_out_a.layout.rank = 3;

  size_t bytes_a = 1 * 128 * 4 * sizeof(float);

  LiteRtTensorBuffer input_a_0, input_a_1, output_a;
  ASSERT_EQ(LiteRtCreateManagedTensorBuffer(env_ptr,
                                            kLiteRtTensorBufferTypeHostMemory,
                                            &type_a_0, bytes_a, &input_a_0),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtCreateManagedTensorBuffer(env_ptr,
                                            kLiteRtTensorBufferTypeHostMemory,
                                            &type_a_1, bytes_a, &input_a_1),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtCreateManagedTensorBuffer(env_ptr,
                                            kLiteRtTensorBufferTypeHostMemory,
                                            &type_out_a, bytes_a, &output_a),
            kLiteRtStatusOk);

  std::vector<LiteRtTensorBuffer> inputs_a = {input_a_0, input_a_1};
  std::vector<LiteRtTensorBuffer> outputs_a = {output_a};

  bool async = false;
  auto run_status_a =
      compiled_model->Run(signature_key, inputs_a, outputs_a, async);
  ASSERT_TRUE(run_status_a.HasValue()) << run_status_a.Error().Message();

  // 3. Resize to Shape B: {2, 128, 4} (larger)
  std::vector<int> shape_b = {2, 128, 4};
  for (size_t i = 0; i < input_names.size(); ++i) {
    auto resize = compiled_model->ResizeInputTensor(
        /*signature_index=*/0, /*input_index=*/i, shape_b);
    ASSERT_TRUE(resize.HasValue()) << resize.Error().Message();
  }

  // 4. Create and Run with Shape B
  LiteRtRankedTensorType type_b_0 = tensor0.Type().second.ranked_tensor_type;
  type_b_0.layout.dimensions[0] = 2;
  type_b_0.layout.dimensions[1] = 128;
  type_b_0.layout.dimensions[2] = 4;
  type_b_0.layout.rank = 3;

  LiteRtRankedTensorType type_b_1 = tensor1.Type().second.ranked_tensor_type;
  type_b_1.layout.dimensions[0] = 2;
  type_b_1.layout.dimensions[1] = 128;
  type_b_1.layout.dimensions[2] = 4;
  type_b_1.layout.rank = 3;

  LiteRtRankedTensorType type_out_b =
      tensor_out.Type().second.ranked_tensor_type;
  type_out_b.layout.dimensions[0] = 2;
  type_out_b.layout.dimensions[1] = 128;
  type_out_b.layout.dimensions[2] = 4;
  type_out_b.layout.rank = 3;

  size_t bytes_b = 2 * 128 * 4 * sizeof(float);

  LiteRtTensorBuffer input_b_0, input_b_1, output_b;
  ASSERT_EQ(LiteRtCreateManagedTensorBuffer(env_ptr,
                                            kLiteRtTensorBufferTypeHostMemory,
                                            &type_b_0, bytes_b, &input_b_0),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtCreateManagedTensorBuffer(env_ptr,
                                            kLiteRtTensorBufferTypeHostMemory,
                                            &type_b_1, bytes_b, &input_b_1),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtCreateManagedTensorBuffer(env_ptr,
                                            kLiteRtTensorBufferTypeHostMemory,
                                            &type_out_b, bytes_b, &output_b),
            kLiteRtStatusOk);

  std::vector<LiteRtTensorBuffer> inputs_b = {input_b_0, input_b_1};
  std::vector<LiteRtTensorBuffer> outputs_b = {output_b};

  auto run_status_b =
      compiled_model->Run(signature_key, inputs_b, outputs_b, async);
  ASSERT_TRUE(run_status_b.HasValue()) << run_status_b.Error().Message();

  // Cleanup
  for (auto& buf : inputs_a) LiteRtDestroyTensorBuffer(buf);
  for (auto& buf : outputs_a) LiteRtDestroyTensorBuffer(buf);
  for (auto& buf : inputs_b) LiteRtDestroyTensorBuffer(buf);
  for (auto& buf : outputs_b) LiteRtDestroyTensorBuffer(buf);

  LiteRtDestroyOptions(jit_compilation_options);
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

namespace {

struct CustomMemory : public HwMemoryInfo {
  void* aligned_data = nullptr;
  size_t size = 0;
};

LiteRtStatus CreateCustomMemory(LiteRtGpuDeviceId, LiteRtGpuQueueId,
                                const LiteRtRankedTensorType*,
                                LiteRtTensorBufferType, size_t bytes,
                                size_t packed_bytes,
                                HwMemoryInfoPtr* hw_memory_info) {
  auto* mem = new CustomMemory();
  mem->size = bytes;
  if (posix_memalign(&mem->aligned_data, 64, bytes) != 0) {
    delete mem;
    return kLiteRtStatusErrorRuntimeFailure;
  }
  mem->raw_handle = mem->aligned_data;
  mem->memory_handle = mem;
  *hw_memory_info = mem;
  return kLiteRtStatusOk;
}

LiteRtStatus DestroyCustomMemory(HwMemoryInfoPtr hw_memory_info) {
  auto* mem = static_cast<CustomMemory*>(hw_memory_info);
  if (mem != nullptr) {
    if (mem->aligned_data != nullptr) {
      free(mem->aligned_data);
    }
    delete mem;
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LockCustomMemory(HwMemoryInfoPtr hw_memory_info,
                              LiteRtTensorBufferLockMode,
                              void** host_memory_ptr) {
  auto* mem = static_cast<CustomMemory*>(hw_memory_info);
  *host_memory_ptr = mem->aligned_data;
  return kLiteRtStatusOk;
}

LiteRtStatus UnlockCustomMemory(HwMemoryInfoPtr) { return kLiteRtStatusOk; }

// Custom memory handler that invalidates (clears) host memory upon unlock,
// simulating hardware buffer unmapping (e.g. munmap / AHardwareBuffer_unlock).
struct InvalidatingCustomMemory : public HwMemoryInfo {
  std::vector<uint8_t> device_storage;
  void* host_mapped_ptr = nullptr;
  size_t size = 0;
};

LiteRtStatus CreateInvalidatingCustomMemory(LiteRtGpuDeviceId, LiteRtGpuQueueId,
                                            const LiteRtRankedTensorType*,
                                            LiteRtTensorBufferType,
                                            size_t bytes, size_t packed_bytes,
                                            HwMemoryInfoPtr* hw_memory_info) {
  auto* mem = new InvalidatingCustomMemory();
  mem->size = bytes;
  mem->device_storage.resize(bytes, 0);
  if (posix_memalign(&mem->host_mapped_ptr, 64, bytes) != 0) {
    delete mem;
    return kLiteRtStatusErrorRuntimeFailure;
  }
  mem->raw_handle = mem->host_mapped_ptr;
  mem->memory_handle = mem;
  *hw_memory_info = mem;
  return kLiteRtStatusOk;
}

LiteRtStatus DestroyInvalidatingCustomMemory(HwMemoryInfoPtr hw_memory_info) {
  auto* mem = static_cast<InvalidatingCustomMemory*>(hw_memory_info);
  if (mem != nullptr) {
    if (mem->host_mapped_ptr != nullptr) {
      free(mem->host_mapped_ptr);
    }
    delete mem;
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LockInvalidatingCustomMemory(HwMemoryInfoPtr hw_memory_info,
                                          LiteRtTensorBufferLockMode,
                                          void** host_memory_ptr) {
  auto* mem = static_cast<InvalidatingCustomMemory*>(hw_memory_info);
  // Restore host memory contents from device storage upon lock.
  std::memcpy(mem->host_mapped_ptr, mem->device_storage.data(), mem->size);
  *host_memory_ptr = mem->host_mapped_ptr;
  return kLiteRtStatusOk;
}

LiteRtStatus UnlockInvalidatingCustomMemory(HwMemoryInfoPtr hw_memory_info) {
  auto* mem = static_cast<InvalidatingCustomMemory*>(hw_memory_info);
  // Persist current host memory to device storage.
  std::memcpy(mem->device_storage.data(), mem->host_mapped_ptr, mem->size);
  // Invalidate host memory to simulate driver unmapping / cache invalidation.
  std::memset(mem->host_mapped_ptr, 0, mem->size);
  return kLiteRtStatusOk;
}

}  // namespace

// This test verifies that CPU-shared input tensor buffers remain mapped and
// valid throughout model execution in CompiledModel::Run().
//
// Lifecycle Diagram:
//
//   Expected (Correct) Lifecycle:
//
//     +--------------------------------+
//     |     CompiledModel::Run()       |
//     |     - RegisterBuffer()         |  Locks buffer -> host_mapped_ptr valid
//     |       (SetCustomAllocation)    |  (is_locked_ = true)
//     |                                |
//     |     - Interpreter::Invoke()    |  CPU kernels execute and read from
//     |                                |  host_mapped_ptr [MUST be valid!]
//     |                                |
//     |     - Cleanup / Return         |  Unlocks buffer (unlock_buffers RAII)
//     |                                |  (is_locked_ = false)
//     +--------------------------------+
//                   |
//                   v
//     +--------------------------------+
//     |        Run() Completed         |  Correct inference results produced
//     +--------------------------------+
//
//   Premature Unlock (Buggy) Lifecycle:
//
//     +--------------------------------+
//     |     CompiledModel::Run()       |
//     |     - RegisterBuffer()         |  Locks buffer -> host_mapped_ptr valid
//     |       (SetCustomAllocation)    |
//     |       (UnlockTensorBuffer)     |  Premature unlock! Invalidate memory
//     |                                |  (e.g. munmap/AHardwareBuffer_unlock)
//     |                                |
//     |     - Interpreter::Invoke()    |  CPU kernels read INVALID host memory!
//     |                                |  ---> Corrupted output or SIGSEGV
//     |                                |
//     |     - Cleanup / Return         |
//     +--------------------------------+
//
// When a non-host-memory buffer (e.g. AHardwareBuffer, OpenCL, GPU, DMA-buf,
// or custom hardware buffer) is passed to a CPU subgraph, LiteRT locks the
// buffer to obtain a CPU virtual address for TfLiteCustomAllocation.
// Unlocking hardware buffers can invalidate or unmap the host virtual address.
// This test uses `InvalidatingCustomMemory` to simulate unmapping/clearing host
// memory upon unlock, ensuring input buffers remain valid during `Invoke()`.
TEST(CompiledModelTest, CpuSharedInputBufferRemainsValidDuringRun) {
  // Environment setup.
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  ASSERT_EQ(
      LiteRtRegisterTensorBufferHandlers(
          env_ptr, kLiteRtTensorBufferTypeUserCustomBuffer,
          CreateInvalidatingCustomMemory, DestroyInvalidatingCustomMemory,
          LockInvalidatingCustomMemory, UnlockInvalidatingCustomMemory,
          /*clear_func=*/nullptr, /*import_func=*/nullptr,
          kLiteRtEnvOptionTagNull, kLiteRtEnvOptionTagNull),
      kLiteRtStatusOk);

  // Create LiteRtModel and check signatures.
  std::string path = testing::GetTestFilePath(kModelFileName);
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
            kLiteRtStatusOk);

  absl::Span<LiteRtSignature> signatures = model->Signatures();
  ASSERT_EQ(signatures.size(), 1);
  absl::string_view signature_key = signatures[0]->Key();

  // Create CompiledModel with CPU accelerator options.
  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorCpu),
            kLiteRtStatusOk);
  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options));
  LiteRtDestroyOptions(jit_compilation_options);

  // Register buffer requirements on buffer_context for input tensor to route
  // through cpu_tensors_ registration path.
  LITERT_ASSERT_OK_AND_ASSIGN(auto interp,
                              GetInterpreter(compiled_model.get()));
  auto* input_tensor0 = interp->input_tensor(0);
  ASSERT_NE(input_tensor0, nullptr);

  LiteRtTensorBufferRequirements requirements;
  LiteRtTensorBufferType supported_types[] = {
      kLiteRtTensorBufferTypeHostMemory};
  ASSERT_EQ(LiteRtCreateTensorBufferRequirements(
                /*num_supported_tensor_buffer_types=*/1, supported_types,
                /*buffer_size=*/sizeof(float) * kTestInput0Size,
                /*num_strides=*/0, /*strides=*/nullptr, &requirements),
            kLiteRtStatusOk);
  ASSERT_EQ(compiled_model->GetBufferContext()->RegisterBufferRequirements(
                input_tensor0, LiteRtTensorBufferRequirementsPtr(requirements)),
            kLiteRtStatusOk);

  // Create input buffers with kLiteRtTensorBufferTypeUserCustomBuffer.
  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<LiteRtTensorBuffer> input_buffers,
      CreateInputBuffersOfType(env_ptr, *model, signature_key,
                               kLiteRtTensorBufferTypeUserCustomBuffer,
                               sizeof(float) * kTestInput0Size));

  {
    void* host_addr = nullptr;
    ASSERT_EQ(LiteRtLockTensorBuffer(input_buffers[0], &host_addr,
                                     kLiteRtTensorBufferLockModeWrite),
              kLiteRtStatusOk);
    std::memcpy(host_addr, kTestInput0Tensor, sizeof(float) * kTestInput0Size);
    ASSERT_EQ(LiteRtUnlockTensorBuffer(input_buffers[0]), kLiteRtStatusOk);
  }
  {
    void* host_addr = nullptr;
    ASSERT_EQ(LiteRtLockTensorBuffer(input_buffers[1], &host_addr,
                                     kLiteRtTensorBufferLockModeWrite),
              kLiteRtStatusOk);
    std::memcpy(host_addr, kTestInput1Tensor, sizeof(float) * kTestInput1Size);
    ASSERT_EQ(LiteRtUnlockTensorBuffer(input_buffers[1]), kLiteRtStatusOk);
  }

  // Create output buffers matching requirements.
  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<LiteRtTensorBuffer> output_buffers,
      CreateOutputBuffersFromRequirements(env_ptr, *model, signature_key,
                                          *compiled_model));

  // Run model.
  bool async = false;
  auto run_res =
      compiled_model->Run(signature_key, input_buffers, output_buffers, async);
  ASSERT_TRUE(run_res.HasValue()) << run_res.Error().Message();

  // Verify that model output was computed correctly using the input buffer
  // data.
  {
    void* host_mem_addr = nullptr;
    ASSERT_EQ(LiteRtLockTensorBuffer(output_buffers[0], &host_mem_addr,
                                     kLiteRtTensorBufferLockModeRead),
              kLiteRtStatusOk);
    absl::Span<const float> output = absl::MakeSpan(
        static_cast<const float*>(host_mem_addr), kTestOutputSize);
    EXPECT_THAT(output, Pointwise(FloatNear(1e-5), kTestOutputTensor));
    ASSERT_EQ(LiteRtUnlockTensorBuffer(output_buffers[0]), kLiteRtStatusOk);
  }

  // Cleanup.
  for (auto& buf : input_buffers) {
    LiteRtDestroyTensorBuffer(buf);
  }
  for (auto& buf : output_buffers) {
    LiteRtDestroyTensorBuffer(buf);
  }
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

// This test guards against buffer lock leaks for CPU-shared tensors in
// CompiledModel::Run() (e.g. b/540540866).
//
// Lifecycle Diagram:
//
//   +--------------------------+
//   |  TensorBuffer Allocated  |  (is_locked_ = false)
//   +--------------------------+
//                 |
//                 v
//   +--------------------------+
//   |   CompiledModel::Run()   |
//   |   - RegisterBuffer()     |  Locks buffer for custom allocation
//   |                          |  (is_locked_ = true)
//   |   - Interpreter::Invoke()|  Executes model kernels
//   |   - Cleanup / Return     |  Unlocks buffer
//   +--------------------------+
//                 |
//                 v
//   +--------------------------+
//   |     Run() Completed      |  (is_locked_ = false)
//   +--------------------------+
//                 |
//                 +---> Caller can immediately lock, read, or reuse buffer
//                       without "Tensor buffer is already locked" error.
//
// When a tensor is routed through the `cpu_tensors_` registration path
// (e.g. non-host-memory buffers shared with CPU subgraphs), CompiledModel
// locks the buffer to obtain host memory for TfLiteCustomAllocation.
// This test verifies that CPU-shared buffers are cleanly unlocked when Run()
// returns, preventing lock leaks across inference steps or pipeline stages.
TEST(CompiledModelTest, CpuSharedTensorBufferUnlockedAfterRun) {
  // Environment setup.
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  ASSERT_EQ(
      LiteRtRegisterTensorBufferHandlers(
          env_ptr, kLiteRtTensorBufferTypeUserCustomBuffer, CreateCustomMemory,
          DestroyCustomMemory, LockCustomMemory, UnlockCustomMemory,
          /*clear_func=*/nullptr, /*import_func=*/nullptr,
          kLiteRtEnvOptionTagNull, kLiteRtEnvOptionTagNull),
      kLiteRtStatusOk);

  // Create LiteRtModel and check signatures.
  std::string path = testing::GetTestFilePath(kModelFileName);
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
            kLiteRtStatusOk);

  absl::Span<LiteRtSignature> signatures = model->Signatures();
  ASSERT_EQ(signatures.size(), 1);
  absl::string_view signature_key = signatures[0]->Key();

  // Create CompiledModel with CPU accelerator options.
  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorCpu),
            kLiteRtStatusOk);
  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options));
  LiteRtDestroyOptions(jit_compilation_options);

  // Register buffer requirements on buffer_context for input tensor to route
  // through cpu_tensors_ registration path.
  LITERT_ASSERT_OK_AND_ASSIGN(auto interp,
                              GetInterpreter(compiled_model.get()));
  auto* input_tensor0 = interp->input_tensor(0);
  ASSERT_NE(input_tensor0, nullptr);

  LiteRtTensorBufferRequirements requirements;
  LiteRtTensorBufferType supported_types[] = {
      kLiteRtTensorBufferTypeHostMemory};
  ASSERT_EQ(LiteRtCreateTensorBufferRequirements(
                /*num_supported_tensor_buffer_types=*/1, supported_types,
                /*buffer_size=*/sizeof(float) * kTestInput0Size,
                /*num_strides=*/0, /*strides=*/nullptr, &requirements),
            kLiteRtStatusOk);
  ASSERT_EQ(compiled_model->GetBufferContext()->RegisterBufferRequirements(
                input_tensor0, LiteRtTensorBufferRequirementsPtr(requirements)),
            kLiteRtStatusOk);

  // Create input buffers with kLiteRtTensorBufferTypeUserCustomBuffer.
  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<LiteRtTensorBuffer> input_buffers,
      CreateInputBuffersOfType(env_ptr, *model, signature_key,
                               kLiteRtTensorBufferTypeUserCustomBuffer,
                               sizeof(float) * kTestInput0Size));

  {
    void* host_addr = nullptr;
    ASSERT_EQ(LiteRtLockTensorBuffer(input_buffers[0], &host_addr,
                                     kLiteRtTensorBufferLockModeWrite),
              kLiteRtStatusOk);
    std::memcpy(host_addr, kTestInput0Tensor, sizeof(float) * kTestInput0Size);
    ASSERT_EQ(LiteRtUnlockTensorBuffer(input_buffers[0]), kLiteRtStatusOk);
  }
  {
    void* host_addr = nullptr;
    ASSERT_EQ(LiteRtLockTensorBuffer(input_buffers[1], &host_addr,
                                     kLiteRtTensorBufferLockModeWrite),
              kLiteRtStatusOk);
    std::memcpy(host_addr, kTestInput1Tensor, sizeof(float) * kTestInput1Size);
    ASSERT_EQ(LiteRtUnlockTensorBuffer(input_buffers[1]), kLiteRtStatusOk);
  }

  // Create output buffers matching requirements.
  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<LiteRtTensorBuffer> output_buffers,
      CreateOutputBuffersFromRequirements(env_ptr, *model, signature_key,
                                          *compiled_model));

  // Run model.
  bool async = false;
  auto run_res =
      compiled_model->Run(signature_key, input_buffers, output_buffers, async);
  ASSERT_TRUE(run_res.HasValue()) << run_res.Error().Message();

  // Verify that the input buffer is NOT left locked after Run().
  void* host_mem_addr = nullptr;
  EXPECT_EQ(LiteRtLockTensorBuffer(input_buffers[0], &host_mem_addr,
                                   kLiteRtTensorBufferLockModeRead),
            kLiteRtStatusOk)
      << "Input buffer was left locked after CompiledModel::Run()";
  if (host_mem_addr != nullptr) {
    EXPECT_EQ(LiteRtUnlockTensorBuffer(input_buffers[0]), kLiteRtStatusOk);
  }

  // Verify that the output buffer is NOT left locked after Run().
  void* host_out_addr = nullptr;
  EXPECT_EQ(LiteRtLockTensorBuffer(output_buffers[0], &host_out_addr,
                                   kLiteRtTensorBufferLockModeRead),
            kLiteRtStatusOk)
      << "Output buffer was left locked after CompiledModel::Run()";
  if (host_out_addr != nullptr) {
    EXPECT_EQ(LiteRtUnlockTensorBuffer(output_buffers[0]), kLiteRtStatusOk);
  }

  // Cleanup.
  for (auto& buf : input_buffers) {
    LiteRtDestroyTensorBuffer(buf);
  }
  for (auto& buf : output_buffers) {
    LiteRtDestroyTensorBuffer(buf);
  }
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

// This test verifies that a tensor buffer can be passed as both an input and an
// output in the same `CompiledModel::Run()` call (e.g. in-place KV cache update
// in LLM execution pipelines).
//
// Lifecycle Diagram:
//
//   +-------------------------------------------------------------+
//   | Shared Buffer (as input_buffers[0] and output_buffers[0])   |
//   +-------------------------------------------------------------+
//                                  |
//                                  v
//   +-------------------------------------------------------------+
//   | CompiledModel::Run()                                        |
//   | - Register Input 0:  Locks shared buffer (first time)       |
//   | - Register Output 0: Reuses locked host address without     |
//   |                      double-locking error                   |
//   | - Interpreter::Invoke(): Executes kernel (in-place)         |
//   | - Cleanup / Return:  Unlocks shared buffer exactly once     |
//   +-------------------------------------------------------------+
//                                  |
//                                  v
//   +-------------------------------------------------------------+
//   | Run() Completed: Buffer is unlocked and usable              |
//   +-------------------------------------------------------------+
TEST(CompiledModelTest, SharedInputAndOutputBuffer) {
  // Environment setup.
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  // Create LiteRtModel and check signatures.
  std::string path = testing::GetTestFilePath(kModelFileName);
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
            kLiteRtStatusOk);

  absl::Span<LiteRtSignature> signatures = model->Signatures();
  ASSERT_EQ(signatures.size(), 1);
  absl::string_view signature_key = signatures[0]->Key();

  // Create CompiledModel with CPU accelerator options.
  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorCpu),
            kLiteRtStatusOk);
  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options));
  LiteRtDestroyOptions(jit_compilation_options);

  // Create input/output buffers matching model dimensions.
  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<LiteRtTensorBuffer> input_buffers,
      CreateInputBuffersFromRequirements(env_ptr, *model, signature_key,
                                         *compiled_model));
  ASSERT_EQ(input_buffers.size(), 2);

  // Use input_buffers[0] as the shared buffer for both input 0 and output 0.
  LiteRtTensorBuffer shared_buffer = input_buffers[0];
  std::vector<LiteRtTensorBuffer> output_buffers = {shared_buffer};

  {
    TensorBuffer cpu_buffer =
        TensorBuffer::WrapCObject(shared_buffer, OwnHandle::kNo);
    cpu_buffer.Write<float>(
        absl::MakeConstSpan(kTestInput0Tensor, kTestInput0Size));
  }
  {
    TensorBuffer cpu_buffer =
        TensorBuffer::WrapCObject(input_buffers[1], OwnHandle::kNo);
    cpu_buffer.Write<float>(
        absl::MakeConstSpan(kTestInput1Tensor, kTestInput1Size));
  }

  // Execute model with the shared buffer passed as both input and output.
  bool async = false;
  auto run_res =
      compiled_model->Run(signature_key, input_buffers, output_buffers, async);
  EXPECT_TRUE(run_res.HasValue()) << run_res.Error().Message();

  if (run_res.HasValue()) {
    // Verify in-place computation output (input0 + input1).
    void* host_mem_addr = nullptr;
    ASSERT_EQ(LiteRtLockTensorBuffer(shared_buffer, &host_mem_addr,
                                     kLiteRtTensorBufferLockModeRead),
              kLiteRtStatusOk);
    absl::Span<const float> output = absl::MakeSpan(
        static_cast<const float*>(host_mem_addr), kTestOutputSize);
    EXPECT_THAT(output, Pointwise(FloatNear(1e-5), kTestOutputTensor));
    ASSERT_EQ(LiteRtUnlockTensorBuffer(shared_buffer), kLiteRtStatusOk);
  }

  // Verify shared_buffer is NOT left locked after Run().
  void* check_addr = nullptr;
  EXPECT_EQ(LiteRtLockTensorBuffer(shared_buffer, &check_addr,
                                   kLiteRtTensorBufferLockModeRead),
            kLiteRtStatusOk)
      << "Shared buffer was left locked after CompiledModel::Run()";
  if (check_addr != nullptr) {
    EXPECT_EQ(LiteRtUnlockTensorBuffer(shared_buffer), kLiteRtStatusOk);
  }

  // Cleanup.
  LiteRtDestroyTensorBuffer(input_buffers[0]);
  LiteRtDestroyTensorBuffer(input_buffers[1]);
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

TEST(CompiledModelTest, SignatureIoTensorsAreNonCpuBeforeRun) {
  // Environment setup.
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  // Create LiteRtModel.
  std::string path = testing::GetTestFilePath(kModelFileName);
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
            kLiteRtStatusOk);

  // Create CompiledModel on CPU.
  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorCpu),
            kLiteRtStatusOk);
  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options));
  LiteRtDestroyOptions(jit_compilation_options);

  LITERT_ASSERT_OK_AND_ASSIGN(tflite::Interpreter * interpreter,
                              GetInterpreter(compiled_model.get()));
  ASSERT_NE(interpreter, nullptr);

  // Verify that immediately after creation, all signature subgraph input and
  // output tensors have allocation_type == kTfLiteNonCpu with null data,
  // preventing TFLite's ArenaPlanner from allocating host arena memory for
  // them.
  for (int input_idx : interpreter->inputs()) {
    const TfLiteTensor* tensor = interpreter->tensor(input_idx);
    ASSERT_NE(tensor, nullptr);
    EXPECT_EQ(tensor->allocation_type, kTfLiteNonCpu);
    EXPECT_EQ(tensor->data.raw, nullptr);
  }

  for (int output_idx : interpreter->outputs()) {
    const TfLiteTensor* tensor = interpreter->tensor(output_idx);
    ASSERT_NE(tensor, nullptr);
    EXPECT_EQ(tensor->allocation_type, kTfLiteNonCpu);
    EXPECT_EQ(tensor->data.raw, nullptr);
  }

  // Calling GetOutputTensorShapes with update_allocation=true should not
  // allocate host arena memory for the I/O tensors either.
  std::vector<LiteRtLayout> output_layouts(interpreter->outputs().size());
  absl::Span<LiteRtLayout> output_layouts_span = absl::MakeSpan(output_layouts);
  LITERT_ASSERT_OK(compiled_model->GetOutputTensorShapes(
      litert::kDefaultSignatureKey, output_layouts_span,
      /*update_allocation=*/true));

  for (int output_idx : interpreter->outputs()) {
    const TfLiteTensor* tensor = interpreter->tensor(output_idx);
    ASSERT_NE(tensor, nullptr);
    EXPECT_EQ(tensor->allocation_type, kTfLiteNonCpu);
    EXPECT_EQ(tensor->data.raw, nullptr);
  }

  // Create input/output buffers and execute model.
  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<LiteRtTensorBuffer> input_buffers,
      CreateInputBuffersFromRequirements(
          env_ptr, *model, litert::kDefaultSignatureKey, *compiled_model));
  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<LiteRtTensorBuffer> output_buffers,
      CreateOutputBuffersFromRequirements(
          env_ptr, *model, litert::kDefaultSignatureKey, *compiled_model));

  {
    TensorBuffer cpu_buffer =
        TensorBuffer::WrapCObject(input_buffers[0], OwnHandle::kNo);
    cpu_buffer.Write<float>(
        absl::MakeConstSpan(kTestInput0Tensor, kTestInput0Size));
  }
  {
    TensorBuffer cpu_buffer =
        TensorBuffer::WrapCObject(input_buffers[1], OwnHandle::kNo);
    cpu_buffer.Write<float>(
        absl::MakeConstSpan(kTestInput1Tensor, kTestInput1Size));
  }

  bool async = false;
  LITERT_ASSERT_OK(compiled_model->Run(litert::kDefaultSignatureKey,
                                       input_buffers, output_buffers, async));

  // Verify that during Run(), CPU host buffers transition to kTfLiteCustom.
  for (int input_idx : interpreter->inputs()) {
    const TfLiteTensor* tensor = interpreter->tensor(input_idx);
    ASSERT_NE(tensor, nullptr);
    EXPECT_EQ(tensor->allocation_type, kTfLiteCustom);
    EXPECT_NE(tensor->data.raw, nullptr);
  }

  for (int output_idx : interpreter->outputs()) {
    const TfLiteTensor* tensor = interpreter->tensor(output_idx);
    ASSERT_NE(tensor, nullptr);
    EXPECT_EQ(tensor->allocation_type, kTfLiteCustom);
    EXPECT_NE(tensor->data.raw, nullptr);
  }

  // Verify model output is correct.
  void* host_mem_addr = nullptr;
  ASSERT_EQ(LiteRtLockTensorBuffer(output_buffers[0], &host_mem_addr,
                                   kLiteRtTensorBufferLockModeRead),
            kLiteRtStatusOk);
  absl::Span<const float> output =
      absl::MakeSpan(static_cast<const float*>(host_mem_addr), kTestOutputSize);
  EXPECT_THAT(output, Pointwise(FloatNear(1e-5), kTestOutputTensor));
  ASSERT_EQ(LiteRtUnlockTensorBuffer(output_buffers[0]), kLiteRtStatusOk);

  // Cleanup.
  for (auto& input_buffer : input_buffers) {
    LiteRtDestroyTensorBuffer(input_buffer);
  }
  for (auto& output_buffer : output_buffers) {
    LiteRtDestroyTensorBuffer(output_buffer);
  }
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

TEST(CompiledModelTest, RunWithUnboundInputUsesZeroFallbackBuffer) {
  // Environment setup.
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  // Create LiteRtModel.
  std::string path = testing::GetTestFilePath(kModelFileName);
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
            kLiteRtStatusOk);

  // Create CompiledModel on CPU.
  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorCpu),
            kLiteRtStatusOk);
  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options));
  LiteRtDestroyOptions(jit_compilation_options);

  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<LiteRtTensorBuffer> input_buffers,
      CreateInputBuffersFromRequirements(
          env_ptr, *model, litert::kDefaultSignatureKey, *compiled_model));
  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<LiteRtTensorBuffer> output_buffers,
      CreateOutputBuffersFromRequirements(
          env_ptr, *model, litert::kDefaultSignatureKey, *compiled_model));
  ASSERT_EQ(input_buffers.size(), 2);

  {
    TensorBuffer cpu_buffer =
        TensorBuffer::WrapCObject(input_buffers[0], OwnHandle::kNo);
    cpu_buffer.Write<float>(
        absl::MakeConstSpan(kTestInput0Tensor, kTestInput0Size));
  }

  // Leave the second input unbound. The runtime must still provide backing
  // memory for it (zero-initialized) instead of failing during invocation.
  std::vector<LiteRtTensorBuffer> run_input_buffers = {input_buffers[0],
                                                       nullptr};

  // Run twice to verify that the fallback buffer is reused across runs.
  for (int run = 0; run < 2; ++run) {
    bool async = false;
    LITERT_ASSERT_OK(compiled_model->Run(litert::kDefaultSignatureKey,
                                         run_input_buffers, output_buffers,
                                         async));

    void* host_mem_addr = nullptr;
    ASSERT_EQ(LiteRtLockTensorBuffer(output_buffers[0], &host_mem_addr,
                                     kLiteRtTensorBufferLockModeRead),
              kLiteRtStatusOk);
    absl::Span<const float> output = absl::MakeSpan(
        static_cast<const float*>(host_mem_addr), kTestOutputSize);
    // The model adds its two inputs, so the output equals the bound input.
    EXPECT_THAT(output, Pointwise(FloatNear(1e-5), kTestInput0Tensor));
    ASSERT_EQ(LiteRtUnlockTensorBuffer(output_buffers[0]), kLiteRtStatusOk);
  }

  // Cleanup.
  for (auto& input_buffer : input_buffers) {
    LiteRtDestroyTensorBuffer(input_buffer);
  }
  for (auto& output_buffer : output_buffers) {
    LiteRtDestroyTensorBuffer(output_buffer);
  }
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

TEST(CompiledModelTest,
     RebindHardwareBufferToHostMemoryUnregistersHardwareBuffer) {
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  ASSERT_EQ(
      LiteRtRegisterTensorBufferHandlers(
          env_ptr, kLiteRtTensorBufferTypeUserCustomBuffer, CreateCustomMemory,
          DestroyCustomMemory, LockCustomMemory, UnlockCustomMemory,
          /*clear_func=*/nullptr, /*import_func=*/nullptr,
          kLiteRtEnvOptionTagNull, kLiteRtEnvOptionTagNull),
      kLiteRtStatusOk);

  std::string path = testing::GetTestFilePath(kModelFileName);
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
            kLiteRtStatusOk);

  absl::Span<LiteRtSignature> signatures = model->Signatures();
  ASSERT_EQ(signatures.size(), 1);
  absl::string_view signature_key = signatures[0]->Key();

  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorCpu),
            kLiteRtStatusOk);
  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options));
  LiteRtDestroyOptions(jit_compilation_options);

  LITERT_ASSERT_OK_AND_ASSIGN(auto interp,
                              GetInterpreter(compiled_model.get()));
  auto* output_tensor0 = interp->output_tensor(0);
  ASSERT_NE(output_tensor0, nullptr);

  // Replace the subgraph with a fake hardware delegate kernel that writes to
  // the buffer registered in buffer_context_ when present, or falls back to the
  // custom CPU allocation on the TfLiteTensor when no hardware buffer is
  // registered.
  TfLiteRegistration delegate_kernel_reg = {};
  delegate_kernel_reg.invoke = [](TfLiteContext* context,
                                  TfLiteNode* node) -> TfLiteStatus {
    auto buffer_context = LiteRtExternalLiteRtBufferContextT::GetInstance(
        reinterpret_cast<TfLiteOpaqueContext*>(context));
    if (!buffer_context.HasValue()) {
      return kTfLiteError;
    }
    TfLiteTensor* out = &context->tensors[node->outputs->data[0]];
    auto hw_buf = (*buffer_context)->GetTensorBuffer(out);
    if (hw_buf.HasValue()) {
      void* addr = nullptr;
      if (LiteRtLockTensorBuffer(hw_buf->get(), &addr,
                                 kLiteRtTensorBufferLockModeWrite) !=
          kLiteRtStatusOk) {
        return kTfLiteError;
      }
      std::memcpy(addr, kTestOutputTensor, sizeof(float) * kTestOutputSize);
      LiteRtUnlockTensorBuffer(hw_buf->get());
      return kTfLiteOk;
    }
    if (out->allocation_type == kTfLiteCustom && out->data.f != nullptr) {
      std::memcpy(out->data.f, kTestOutputTensor,
                  sizeof(float) * kTestOutputSize);
      return kTfLiteOk;
    }
    return kTfLiteError;
  };
  TfLiteDelegate delegate = TfLiteDelegateCreate();
  delegate.data_ = &delegate_kernel_reg;
  delegate.Prepare = [](TfLiteContext* context,
                        TfLiteDelegate* delegate) -> TfLiteStatus {
    TfLiteIntArray* plan = nullptr;
    if (context->GetExecutionPlan(context, &plan) != kTfLiteOk) {
      return kTfLiteError;
    }
    return context->ReplaceNodeSubsetsWithDelegateKernels(
        context, *static_cast<TfLiteRegistration*>(delegate->data_), plan,
        delegate);
  };
  ASSERT_EQ(interp->ModifyGraphWithDelegate(&delegate), kTfLiteOk);

  // Register hardware buffer requirements on output_tensor0 so that
  // kLiteRtTensorBufferTypeUserCustomBuffer takes the buffer_context_
  // registration path, while kLiteRtTensorBufferTypeHostMemory takes the
  // cpu_buffer_requires_sync path.
  LiteRtTensorBufferRequirements requirements;
  LiteRtTensorBufferType supported_types[] = {
      kLiteRtTensorBufferTypeUserCustomBuffer};
  ASSERT_EQ(LiteRtCreateTensorBufferRequirements(
                /*num_supported_tensor_buffer_types=*/1, supported_types,
                /*buffer_size=*/sizeof(float) * kTestOutputSize,
                /*num_strides=*/0, /*strides=*/nullptr, &requirements),
            kLiteRtStatusOk);
  ASSERT_EQ(
      compiled_model->GetBufferContext()->RegisterBufferRequirements(
          output_tensor0, LiteRtTensorBufferRequirementsPtr(requirements)),
      kLiteRtStatusOk);

  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<LiteRtTensorBuffer> input_buffers,
      CreateInputBuffersFromRequirements(env_ptr, *model, signature_key,
                                         *compiled_model));
  {
    TensorBuffer cpu_buffer =
        TensorBuffer::WrapCObject(input_buffers[0], OwnHandle::kNo);
    cpu_buffer.Write<float>(
        absl::MakeConstSpan(kTestInput0Tensor, kTestInput0Size));
  }
  {
    TensorBuffer cpu_buffer =
        TensorBuffer::WrapCObject(input_buffers[1], OwnHandle::kNo);
    cpu_buffer.Write<float>(
        absl::MakeConstSpan(kTestInput1Tensor, kTestInput1Size));
  }

  // Run 1: Bind a hardware buffer (kLiteRtTensorBufferTypeUserCustomBuffer)
  // for output 0.
  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<LiteRtTensorBuffer> hw_output_buffers,
      CreateOutputBuffersOfType(env_ptr, *model, signature_key,
                                kLiteRtTensorBufferTypeUserCustomBuffer,
                                sizeof(float) * kTestOutputSize));

  bool async = false;
  LITERT_ASSERT_OK(compiled_model->Run(signature_key, input_buffers,
                                       hw_output_buffers, async));
  EXPECT_TRUE(compiled_model->GetBufferContext()
                  ->GetTensorBuffer(output_tensor0)
                  .HasValue());

  // Seed hw_output_buffers[0] with sentinel values to ensure Run 2 does not
  // touch it.
  const float kSentinelOutput[] = {99.0f, 199.0f};
  {
    TensorBuffer hw_buffer =
        TensorBuffer::WrapCObject(hw_output_buffers[0], OwnHandle::kNo);
    hw_buffer.Write<float>(
        absl::MakeConstSpan(kSentinelOutput, kTestOutputSize));
  }

  // Run 2: Rebind output 0 to a kLiteRtTensorBufferTypeHostMemory buffer.
  // RegisterBuffer must unregister the stale hardware buffer from
  // buffer_context_ and bind the kHostMemory buffer via custom allocation.
  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<LiteRtTensorBuffer> host_output_buffers,
      CreateOutputBuffersOfType(env_ptr, *model, signature_key,
                                kLiteRtTensorBufferTypeHostMemory,
                                sizeof(float) * kTestOutputSize));
  LITERT_ASSERT_OK(compiled_model->Run(signature_key, input_buffers,
                                       host_output_buffers, async));

  EXPECT_FALSE(compiled_model->GetBufferContext()
                   ->GetTensorBuffer(output_tensor0)
                   .HasValue());

  {
    void* host_mem_addr = nullptr;
    ASSERT_EQ(LiteRtLockTensorBuffer(host_output_buffers[0], &host_mem_addr,
                                     kLiteRtTensorBufferLockModeRead),
              kLiteRtStatusOk);
    absl::Span<const float> output = absl::MakeSpan(
        static_cast<const float*>(host_mem_addr), kTestOutputSize);
    EXPECT_THAT(output, Pointwise(FloatNear(1e-5), kTestOutputTensor));
    ASSERT_EQ(LiteRtUnlockTensorBuffer(host_output_buffers[0]),
              kLiteRtStatusOk);
  }
  {
    void* hw_mem_addr = nullptr;
    ASSERT_EQ(LiteRtLockTensorBuffer(hw_output_buffers[0], &hw_mem_addr,
                                     kLiteRtTensorBufferLockModeRead),
              kLiteRtStatusOk);
    absl::Span<const float> hw_output =
        absl::MakeSpan(static_cast<const float*>(hw_mem_addr), kTestOutputSize);
    EXPECT_THAT(hw_output, Pointwise(FloatNear(1e-5), kSentinelOutput));
    ASSERT_EQ(LiteRtUnlockTensorBuffer(hw_output_buffers[0]), kLiteRtStatusOk);
  }

  for (auto& buf : input_buffers) {
    LiteRtDestroyTensorBuffer(buf);
  }
  for (auto& buf : hw_output_buffers) {
    LiteRtDestroyTensorBuffer(buf);
  }
  for (auto& buf : host_output_buffers) {
    LiteRtDestroyTensorBuffer(buf);
  }
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

// Builds a two-signature ("sig_a", "sig_b") model where each signature's
// subgraph contains a DISPATCH_OP with custom options naming "func_a" and
// "func_b" respectively.
Expected<flatbuffers::DetachedBuffer> BuildMultiSignatureDispatchModel() {
  std::ifstream input_file(testing::GetTestFilePath(kModelFileName),
                           std::ios::binary);
  if (!input_file.is_open()) {
    return Unexpected(kLiteRtStatusErrorNotFound,
                      "Failed to open simple_model.tflite");
  }
  const std::string original_model((std::istreambuf_iterator<char>(input_file)),
                                   std::istreambuf_iterator<char>());

  std::unique_ptr<tflite::ModelT> tfl_model =
      tflite::UnPackModel(original_model.data());
  if (tfl_model == nullptr || tfl_model->subgraphs.size() != 1) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Expected one subgraph");
  }

  const uint32_t dispatch_opcode_index = tfl_model->operator_codes.size();
  auto dispatch_opcode = std::make_unique<tflite::OperatorCodeT>();
  dispatch_opcode->builtin_code = tflite::BuiltinOperator_CUSTOM;
  dispatch_opcode->deprecated_builtin_code =
      static_cast<int8_t>(tflite::BuiltinOperator_CUSTOM);
  dispatch_opcode->custom_code =
      std::string(internal::kLiteRtDispatchOpCustomName);
  tfl_model->operator_codes.push_back(std::move(dispatch_opcode));

  tfl_model->subgraphs.push_back(
      std::make_unique<tflite::SubGraphT>(*tfl_model->subgraphs[0]));

  auto set_dispatch_op = [&](tflite::SubGraphT& subgraph,
                             absl::string_view func_name) {
    tflite::OperatorT& op = *subgraph.operators[0];
    op.opcode_index = dispatch_opcode_index;
    op.builtin_options.Reset();
    auto opts = internal::MakeDispatchOpOptions({
        .bytecode_size = 16,
        .bytecode_offset = 0,
        .name = std::string(func_name),
    });
    op.custom_options.assign(opts.Data(), opts.Data() + opts.Size());
    op.custom_options_format = tflite::CustomOptionsFormat_FLEXBUFFERS;
  };
  set_dispatch_op(*tfl_model->subgraphs[0], "func_a");
  set_dispatch_op(*tfl_model->subgraphs[1], "func_b");

  auto make_signature = [](absl::string_view key, uint32_t subgraph_index,
                           const tflite::SubGraphT& subgraph) {
    auto sig = std::make_unique<tflite::SignatureDefT>();
    sig->signature_key = std::string(key);
    sig->subgraph_index = subgraph_index;
    for (int32_t input_idx : subgraph.inputs) {
      auto tensor_map = std::make_unique<tflite::TensorMapT>();
      tensor_map->name = subgraph.tensors[input_idx]->name;
      tensor_map->tensor_index = input_idx;
      sig->inputs.push_back(std::move(tensor_map));
    }
    for (int32_t output_idx : subgraph.outputs) {
      auto tensor_map = std::make_unique<tflite::TensorMapT>();
      tensor_map->name = subgraph.tensors[output_idx]->name;
      tensor_map->tensor_index = output_idx;
      sig->outputs.push_back(std::move(tensor_map));
    }
    return sig;
  };
  tfl_model->signature_defs.clear();
  tfl_model->signature_defs.push_back(
      make_signature("sig_a", 0, *tfl_model->subgraphs[0]));
  tfl_model->signature_defs.push_back(
      make_signature("sig_b", 1, *tfl_model->subgraphs[1]));

  flatbuffers::FlatBufferBuilder builder;
  tflite::FinishModelBuffer(builder,
                            tflite::Model::Pack(builder, tfl_model.get()));
  return builder.Release();
}

struct ExpectedFunctionsCapture {
  bool delegate_created = false;
  std::vector<std::string> expected_function_names;

  static LiteRtStatus GetName(LiteRtAcceleratorConst accelerator,
                              const char** name) {
    *name = "ExpectedFunctionsCaptureAccelerator";
    return kLiteRtStatusOk;
  }

  static LiteRtStatus GetVersion(LiteRtAcceleratorConst accelerator,
                                 LiteRtApiVersion* version) {
    *version = {1, 0, 0};
    return kLiteRtStatusOk;
  }

  static LiteRtStatus GetHardwareSupport(
      LiteRtAcceleratorConst accelerator,
      LiteRtHwAcceleratorSet* supported_hardware) {
    *supported_hardware = kLiteRtHwAcceleratorCpu;
    return kLiteRtStatusOk;
  }

  static LiteRtStatus CreateDelegate(LiteRtRuntimeContext* runtime_context,
                                     LiteRtEnvironment env,
                                     LiteRtAcceleratorConst accelerator,
                                     LiteRtOptions options,
                                     LiteRtDelegateWrapper* delegate) {
    auto* capture = static_cast<ExpectedFunctionsCapture*>(accelerator->data);
    capture->delegate_created = true;
    capture->expected_function_names.clear();
    auto opaque = OpaqueOptions::WrapCObject(options->options, OwnHandle::kNo);
    if (auto dispatch_opts =
            FindOpaqueOptions<internal::DispatchDelegateOptions>(opaque);
        dispatch_opts) {
      if (auto names = dispatch_opts->GetExpectedFunctionNames(); names) {
        capture->expected_function_names = std::move(*names);
      }
    }
    *delegate = nullptr;
    return kLiteRtStatusOk;
  }
};

void RegisterExpectedFunctionsCaptureAccelerator(
    LiteRtEnvironment env, ExpectedFunctionsCapture* capture) {
  LiteRtAccelerator accelerator = nullptr;
  ASSERT_EQ(LiteRtCreateAccelerator(&accelerator), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetAcceleratorGetName(accelerator,
                                        ExpectedFunctionsCapture::GetName),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetAcceleratorGetVersion(
                accelerator, ExpectedFunctionsCapture::GetVersion),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetAcceleratorGetHardwareSupport(
                accelerator, ExpectedFunctionsCapture::GetHardwareSupport),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetDelegateFunction(accelerator,
                                      ExpectedFunctionsCapture::CreateDelegate),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtRegisterAccelerator(env, accelerator, capture,
                                      /*ReleaseData=*/nullptr),
            kLiteRtStatusOk);
}

TEST(CompiledModelTest, SelectedSignaturesForwardsExpectedDispatchFunctions) {
  LITERT_ASSERT_OK_AND_ASSIGN(flatbuffers::DetachedBuffer model_buffer,
                              BuildMultiSignatureDispatchModel());

  TfLiteRegistration dispatch_op_reg{};
  dispatch_op_reg.builtin_code = kTfLiteBuiltinCustom;
  dispatch_op_reg.custom_name = internal::kLiteRtDispatchOpCustomName.data();
  dispatch_op_reg.prepare = [](TfLiteContext*, TfLiteNode*) {
    return kTfLiteOk;
  };
  dispatch_op_reg.invoke = [](TfLiteContext*, TfLiteNode*) {
    return kTfLiteOk;
  };

  auto run_with_selected_signatures = [&](absl::Span<const StringView>
                                              selected_signatures,
                                          ExpectedFunctionsCapture& capture) {
    LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                                LiteRtEnvironmentT::CreateWithOptions({}));
    LiteRtEnvironmentT* env_ptr = env.release();
    RegisterExpectedFunctionsCaptureAccelerator(env_ptr, &capture);

    LiteRtModel model = nullptr;
    ASSERT_EQ(LiteRtCreateModelFromBuffer(env_ptr, model_buffer.data(),
                                          model_buffer.size(), &model),
              kLiteRtStatusOk);

    LiteRtOptions jit_compilation_options = nullptr;
    ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
    ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                   kLiteRtHwAcceleratorCpu),
              kLiteRtStatusOk);
    jit_compilation_options->custom_tflite_op_registrations.push_back(
        &dispatch_op_reg);

    if (!selected_signatures.empty()) {
      LITERT_ASSERT_OK_AND_ASSIGN(auto runtime_options,
                                  RuntimeOptions::Create());
      LITERT_ASSERT_OK(
          runtime_options.SetSelectedSignatures(selected_signatures));
      const char* identifier = nullptr;
      void* payload = nullptr;
      void (*payload_deleter)(void*) = nullptr;
      ASSERT_EQ(
          LrtGetOpaqueRuntimeOptionsData(runtime_options.Get(), &identifier,
                                         &payload, &payload_deleter),
          kLiteRtStatusOk);
      LiteRtOpaqueOptions opaque_opts = nullptr;
      ASSERT_EQ(LiteRtCreateOpaqueOptions(identifier, payload, payload_deleter,
                                          &opaque_opts),
                kLiteRtStatusOk);
      ASSERT_EQ(LiteRtAddOpaqueOptions(jit_compilation_options, opaque_opts),
                kLiteRtStatusOk);
    }

    LITERT_ASSERT_OK_AND_ASSIGN(
        LiteRtCompiledModelT::Ptr compiled_model,
        LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options));
    LiteRtDestroyOptions(jit_compilation_options);
    LiteRtDestroyModel(model);
    LiteRtDestroyEnvironment(env_ptr);
  };

  // Selecting only "sig_b" forwards only "func_b".
  {
    ExpectedFunctionsCapture capture;
    const StringView selected[] = {"sig_b"};
    run_with_selected_signatures(selected, capture);
    ASSERT_TRUE(capture.delegate_created);
    EXPECT_THAT(capture.expected_function_names, ElementsAre("func_b"));
  }

  // Selecting both signatures forwards both dispatch functions in subgraph
  // order.
  {
    ExpectedFunctionsCapture capture;
    const StringView selected[] = {"sig_a", "sig_b"};
    run_with_selected_signatures(selected, capture);
    ASSERT_TRUE(capture.delegate_created);
    EXPECT_THAT(capture.expected_function_names,
                ElementsAre("func_a", "func_b"));
  }

  // Without signature selection, expected_function_names is left empty so all
  // graphs remain enabled by default.
  {
    ExpectedFunctionsCapture capture;
    run_with_selected_signatures({}, capture);
    ASSERT_TRUE(capture.delegate_created);
    EXPECT_TRUE(capture.expected_function_names.empty());
  }
}

// This test verifies that an intentionally unaligned HostMemory buffer is
// rejected from backend registration when the backend requires 4096B alignment,
// triggering a fallback to CPU custom allocation and unlocking the buffer
// appropriately.
TEST(CompiledModelTest, HostMemoryUnalignedFallsBackToCpuAllocation) {
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();
  ASSERT_EQ(
      LiteRtRegisterTensorBufferHandlers(
          env_ptr, kLiteRtTensorBufferTypeUserCustomBuffer, CreateCustomMemory,
          DestroyCustomMemory, LockCustomMemory, UnlockCustomMemory,
          /*clear_func=*/nullptr, /*import_func=*/nullptr,
          kLiteRtEnvOptionTagNull, kLiteRtEnvOptionTagNull),
      kLiteRtStatusOk);

  std::string path = testing::GetTestFilePath(kModelFileName);
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
            kLiteRtStatusOk);

  absl::Span<LiteRtSignature> signatures = model->Signatures();
  ASSERT_EQ(signatures.size(), 1);
  absl::string_view signature_key = signatures[0]->Key();

  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorCpu),
            kLiteRtStatusOk);
  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options));
  LiteRtDestroyOptions(jit_compilation_options);

  LITERT_ASSERT_OK_AND_ASSIGN(auto interp,
                              GetInterpreter(compiled_model.get()));
  auto* output_tensor0 = interp->output_tensor(0);
  ASSERT_NE(output_tensor0, nullptr);

  // Register buffer requirements on output_tensor0 for HostMemory with 4096
  // alignment.
  LiteRtTensorBufferRequirements requirements;
  LiteRtTensorBufferType supported_types[] = {
      kLiteRtTensorBufferTypeHostMemory,
      kLiteRtTensorBufferTypeUserCustomBuffer};
  ASSERT_EQ(LiteRtCreateTensorBufferRequirementsWithAlignment(
                /*num_supported_tensor_buffer_types=*/2, supported_types,
                /*buffer_size=*/sizeof(float) * kTestOutputSize,
                /*num_strides=*/0, /*strides=*/nullptr, /*alignment=*/4096,
                &requirements),
            kLiteRtStatusOk);
  ASSERT_EQ(
      compiled_model->GetBufferContext()->RegisterBufferRequirements(
          output_tensor0, LiteRtTensorBufferRequirementsPtr(requirements)),
      kLiteRtStatusOk);

  // Fake delegate to ensure tensor is not in cpu_tensors_
  TfLiteRegistration delegate_kernel_reg = {};
  delegate_kernel_reg.builtin_code = kTfLiteBuiltinDelegate;
  delegate_kernel_reg.custom_name = "FakeDelegate";
  delegate_kernel_reg.invoke = [](TfLiteContext* context,
                                  TfLiteNode* node) -> TfLiteStatus {
    return kTfLiteOk;
  };
  TfLiteDelegate delegate = TfLiteDelegateCreate();
  delegate.data_ = &delegate_kernel_reg;
  delegate.Prepare = [](TfLiteContext* context,
                        TfLiteDelegate* delegate) -> TfLiteStatus {
    TfLiteIntArray* plan = nullptr;
    if (context->GetExecutionPlan(context, &plan) != kTfLiteOk) {
      return kTfLiteError;
    }
    return context->ReplaceNodeSubsetsWithDelegateKernels(
        context, *static_cast<TfLiteRegistration*>(delegate->data_), plan,
        delegate);
  };
  ASSERT_EQ(interp->ModifyGraphWithDelegate(&delegate), kTfLiteOk);

  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<LiteRtTensorBuffer> input_buffers,
      CreateInputBuffersFromRequirements(env_ptr, *model, signature_key,
                                         *compiled_model));
  {
    TensorBuffer cpu_buffer =
        TensorBuffer::WrapCObject(input_buffers[0], OwnHandle::kNo);
    cpu_buffer.Write<float>(
        absl::MakeConstSpan(kTestInput0Tensor, kTestInput0Size));
  }
  {
    TensorBuffer cpu_buffer =
        TensorBuffer::WrapCObject(input_buffers[1], OwnHandle::kNo);
    cpu_buffer.Write<float>(
        absl::MakeConstSpan(kTestInput1Tensor, kTestInput1Size));
  }

  // Bind a hardware buffer (Custom) first to simulate pre-existing delegate
  // registration
  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<LiteRtTensorBuffer> hw_output_buffers,
      CreateOutputBuffersOfType(env_ptr, *model, signature_key,
                                kLiteRtTensorBufferTypeUserCustomBuffer,
                                sizeof(float) * kTestOutputSize));

  bool async = false;
  LITERT_ASSERT_OK(compiled_model->Run(signature_key, input_buffers,
                                       hw_output_buffers, async));
  // Delegate buffer is registered.
  EXPECT_TRUE(compiled_model->GetBufferContext()
                  ->GetTensorBuffer(output_tensor0)
                  .HasValue());

  // Now create an unaligned HostMemory buffer.
  size_t alloc_size = sizeof(float) * kTestOutputSize + 4096;
  std::unique_ptr<void, decltype(&std::free)> raw_mem(std::malloc(alloc_size),
                                                      &std::free);
  uintptr_t unaligned_addr = reinterpret_cast<uintptr_t>(raw_mem.get()) + 64;
  if (unaligned_addr % 4096 == 0) {
    unaligned_addr += 64;
  }
  void* unaligned_ptr = reinterpret_cast<void*>(unaligned_addr);

  auto tensor_type_expected = litert::internal::ConvertTensorType(
      reinterpret_cast<const TfLiteOpaqueTensor*>(output_tensor0));
  ASSERT_TRUE(tensor_type_expected);
  auto tensor_type = static_cast<LiteRtRankedTensorType>(*tensor_type_expected);

  LiteRtTensorBuffer unaligned_buffer;
  ASSERT_EQ(LiteRtCreateTensorBufferFromHostMemory(
                &tensor_type, unaligned_ptr, sizeof(float) * kTestOutputSize,
                nullptr, &unaligned_buffer),
            kLiteRtStatusOk);

  std::vector<LiteRtTensorBuffer> unaligned_output_buffers = {unaligned_buffer};

  // Run with unaligned buffer. Should unregister the previous hardware buffer
  // and fallback to CPU sync.
  LITERT_ASSERT_OK(compiled_model->Run(signature_key, input_buffers,
                                       unaligned_output_buffers, async));

  EXPECT_FALSE(compiled_model->GetBufferContext()
                   ->GetTensorBuffer(output_tensor0)
                   .HasValue());

  {
    void* host_mem_addr = nullptr;
    ASSERT_EQ(LiteRtLockTensorBuffer(unaligned_buffer, &host_mem_addr,
                                     kLiteRtTensorBufferLockModeRead),
              kLiteRtStatusOk);
    // output won't have kTestOutputTensor since delegate doesn't do anything,
    // but it will have whatever CPU sync filled (likely zero or undefined).
    // Actually we don't care about correctness here, just that it fallback
    // didn't crash.
    ASSERT_EQ(LiteRtUnlockTensorBuffer(unaligned_buffer), kLiteRtStatusOk);
  }

  LiteRtDestroyTensorBuffer(unaligned_buffer);
  for (auto& buf : input_buffers) {
    LiteRtDestroyTensorBuffer(buf);
  }
  for (auto& buf : hw_output_buffers) {
    LiteRtDestroyTensorBuffer(buf);
  }
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

// 2. Aligned (4096B) `HostMemory` buffer registers directly (`kTfLiteNonCpu`,
// zero-copy).
TEST(CompiledModelTest, HostMemoryAlignedRegistersDirectly) {
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  LITERT_ASSERT_OK_AND_ASSIGN(flatbuffers::DetachedBuffer model_buffer,
                              BuildMultiSignatureDispatchModel());
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromBuffer(env_ptr, model_buffer.data(),
                                        model_buffer.size(), &model),
            kLiteRtStatusOk);

  absl::Span<LiteRtSignature> signatures = model->Signatures();
  ASSERT_EQ(signatures.size(), 2);
  absl::string_view signature_key = signatures[0]->Key();

  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorCpu),
            kLiteRtStatusOk);

  TfLiteRegistration dispatch_op_reg{};
  dispatch_op_reg.builtin_code = kTfLiteBuiltinCustom;
  dispatch_op_reg.custom_name = internal::kLiteRtDispatchOpCustomName.data();
  dispatch_op_reg.prepare = [](TfLiteContext*, TfLiteNode*) {
    return kTfLiteOk;
  };
  dispatch_op_reg.invoke = [](TfLiteContext*, TfLiteNode*) {
    return kTfLiteOk;
  };
  jit_compilation_options->custom_tflite_op_registrations.push_back(
      &dispatch_op_reg);
  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options));
  LiteRtDestroyOptions(jit_compilation_options);

  LITERT_ASSERT_OK_AND_ASSIGN(auto interp,
                              GetInterpreter(compiled_model.get()));
  auto* output_tensor0 = interp->output_tensor(0);
  ASSERT_NE(output_tensor0, nullptr);

  LiteRtTensorBufferRequirements requirements;
  LiteRtTensorBufferType supported_types[] = {
      kLiteRtTensorBufferTypeHostMemory};
  ASSERT_EQ(LiteRtCreateTensorBufferRequirementsWithAlignment(
                /*num_supported_tensor_buffer_types=*/1, supported_types,
                /*buffer_size=*/sizeof(float) * kTestOutputSize,
                /*num_strides=*/0, /*strides=*/nullptr, /*alignment=*/4096,
                &requirements),
            kLiteRtStatusOk);
  ASSERT_EQ(
      compiled_model->GetBufferContext()->RegisterBufferRequirements(
          output_tensor0, LiteRtTensorBufferRequirementsPtr(requirements)),
      kLiteRtStatusOk);

  // Fake delegate to ensure tensor is not in cpu_tensors_
  TfLiteRegistration delegate_kernel_reg = {};
  delegate_kernel_reg.builtin_code = kTfLiteBuiltinDelegate;
  delegate_kernel_reg.custom_name = "FakeDelegate";
  delegate_kernel_reg.invoke = [](TfLiteContext* context,
                                  TfLiteNode* node) -> TfLiteStatus {
    return kTfLiteOk;
  };
  TfLiteDelegate delegate = TfLiteDelegateCreate();
  delegate.data_ = &delegate_kernel_reg;
  delegate.Prepare = [](TfLiteContext* context,
                        TfLiteDelegate* delegate) -> TfLiteStatus {
    TfLiteIntArray* plan = nullptr;
    if (context->GetExecutionPlan(context, &plan) != kTfLiteOk) {
      return kTfLiteError;
    }
    return context->ReplaceNodeSubsetsWithDelegateKernels(
        context, *static_cast<TfLiteRegistration*>(delegate->data_), plan,
        delegate);
  };
  ASSERT_EQ(interp->ModifyGraphWithDelegate(&delegate), kTfLiteOk);

  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<LiteRtTensorBuffer> input_buffers,
      CreateInputBuffersFromRequirements(env_ptr, *model, signature_key,
                                         *compiled_model));
  {
    TensorBuffer cpu_buffer =
        TensorBuffer::WrapCObject(input_buffers[0], OwnHandle::kNo);
    cpu_buffer.Write<float>(
        absl::MakeConstSpan(kTestInput0Tensor, kTestInput0Size));
  }
  {
    TensorBuffer cpu_buffer =
        TensorBuffer::WrapCObject(input_buffers[1], OwnHandle::kNo);
    cpu_buffer.Write<float>(
        absl::MakeConstSpan(kTestInput1Tensor, kTestInput1Size));
  }

  // Create aligned HostMemory buffer.
  size_t alloc_size = sizeof(float) * kTestOutputSize + 4096;
  std::unique_ptr<void, decltype(&std::free)> raw_mem(std::malloc(alloc_size),
                                                      &std::free);
  uintptr_t aligned_addr = reinterpret_cast<uintptr_t>(raw_mem.get());
  if (aligned_addr % 4096 != 0) {
    aligned_addr = (aligned_addr + 4095) & ~4095;
  }
  void* aligned_ptr = reinterpret_cast<void*>(aligned_addr);

  auto tensor_type_expected = litert::internal::ConvertTensorType(
      reinterpret_cast<const TfLiteOpaqueTensor*>(output_tensor0));
  ASSERT_TRUE(tensor_type_expected);
  auto tensor_type = static_cast<LiteRtRankedTensorType>(*tensor_type_expected);

  LiteRtTensorBuffer aligned_buffer;
  ASSERT_EQ(LiteRtCreateTensorBufferFromHostMemory(
                &tensor_type, aligned_ptr, sizeof(float) * kTestOutputSize,
                nullptr, &aligned_buffer),
            kLiteRtStatusOk);

  std::vector<LiteRtTensorBuffer> aligned_output_buffers = {aligned_buffer};

  bool async = false;
  LITERT_ASSERT_OK(compiled_model->Run(signature_key, input_buffers,
                                       aligned_output_buffers, async));

  // Buffer should be registered in buffer context.
  EXPECT_TRUE(compiled_model->GetBufferContext()
                  ->GetTensorBuffer(output_tensor0)
                  .HasValue());
  EXPECT_EQ(output_tensor0->allocation_type, kTfLiteNonCpu);

  {
    void* host_mem_addr = nullptr;
    ASSERT_EQ(LiteRtLockTensorBuffer(aligned_buffer, &host_mem_addr,
                                     kLiteRtTensorBufferLockModeRead),
              kLiteRtStatusOk);
    ASSERT_EQ(LiteRtUnlockTensorBuffer(aligned_buffer), kLiteRtStatusOk);
  }

  LiteRtDestroyTensorBuffer(aligned_buffer);
  for (auto& buf : input_buffers) {
    LiteRtDestroyTensorBuffer(buf);
  }
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

// 3. Partial delegation (`cpu_tensors_` contains tensor ID, AND
// `buffer_context_` has `HostMemory` requirements): `HostMemory` user buffer is
// NOT registered into `buffer_context_`, only locked once (`kTfLiteCustom`).
TEST(CompiledModelTest, PartialDelegationHostMemoryAvoidsDoubleLock) {
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  std::string path = testing::GetTestFilePath(kModelFileName);
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromFile(env_ptr, path.c_str(), &model),
            kLiteRtStatusOk);

  absl::Span<LiteRtSignature> signatures = model->Signatures();
  ASSERT_EQ(signatures.size(), 1);
  absl::string_view signature_key = signatures[0]->Key();

  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorCpu),
            kLiteRtStatusOk);
  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options));
  LiteRtDestroyOptions(jit_compilation_options);

  LITERT_ASSERT_OK_AND_ASSIGN(auto interp,
                              GetInterpreter(compiled_model.get()));
  auto* input_tensor0 = interp->input_tensor(0);
  ASSERT_NE(input_tensor0, nullptr);

  // Setup partial delegation scenario: CPU requires the tensor.
  LiteRtTensorBufferRequirements requirements;
  LiteRtTensorBufferType supported_types[] = {
      kLiteRtTensorBufferTypeHostMemory};
  ASSERT_EQ(LiteRtCreateTensorBufferRequirements(
                /*num_supported_tensor_buffer_types=*/1, supported_types,
                /*buffer_size=*/sizeof(float) * kTestInput0Size,
                /*num_strides=*/0, /*strides=*/nullptr, &requirements),
            kLiteRtStatusOk);
  ASSERT_EQ(compiled_model->GetBufferContext()->RegisterBufferRequirements(
                input_tensor0, LiteRtTensorBufferRequirementsPtr(requirements)),
            kLiteRtStatusOk);

  // Register a fake delegate that just tries to allocate tensor buffer and lock
  // it to simulate double-lock scenario
  TfLiteRegistration delegate_kernel_reg = {};
  delegate_kernel_reg.invoke = [](TfLiteContext* context,
                                  TfLiteNode* node) -> TfLiteStatus {
    auto buffer_context = LiteRtExternalLiteRtBufferContextT::GetInstance(
        reinterpret_cast<TfLiteOpaqueContext*>(context));
    if (!buffer_context.HasValue()) {
      return kTfLiteError;
    }
    TfLiteTensor* in = &context->tensors[node->inputs->data[0]];
    auto hw_buf = (*buffer_context)->GetTensorBuffer(in);
    if (hw_buf.HasValue()) {
      // It was registered in buffer_context! This would cause double-lock.
      void* addr = nullptr;
      if (LiteRtLockTensorBuffer(hw_buf->get(), &addr,
                                 kLiteRtTensorBufferLockModeRead) !=
          kLiteRtStatusOk) {
        return kTfLiteError;  // Fail on double lock
      }
      LiteRtUnlockTensorBuffer(hw_buf->get());
      return kTfLiteError;  // We expect it to NOT be registered!
    }

    // Success: it wasn't registered in buffer_context_ and is just available in
    // CPU memory.
    if (in->allocation_type == kTfLiteCustom && in->data.f != nullptr) {
      // It is accessible.
      return kTfLiteOk;
    }
    return kTfLiteError;
  };

  TfLiteDelegate delegate = TfLiteDelegateCreate();
  delegate.data_ = &delegate_kernel_reg;
  delegate.Prepare = [](TfLiteContext* context,
                        TfLiteDelegate* delegate) -> TfLiteStatus {
    TfLiteIntArray* plan = nullptr;
    if (context->GetExecutionPlan(context, &plan) != kTfLiteOk) {
      return kTfLiteError;
    }
    return context->ReplaceNodeSubsetsWithDelegateKernels(
        context, *static_cast<TfLiteRegistration*>(delegate->data_), plan,
        delegate);
  };
  ASSERT_EQ(interp->ModifyGraphWithDelegate(&delegate), kTfLiteOk);

  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<LiteRtTensorBuffer> input_buffers,
      CreateInputBuffersOfType(env_ptr, *model, signature_key,
                               kLiteRtTensorBufferTypeHostMemory,
                               sizeof(float) * kTestInput0Size));

  {
    TensorBuffer cpu_buffer =
        TensorBuffer::WrapCObject(input_buffers[0], OwnHandle::kNo);
    cpu_buffer.Write<float>(
        absl::MakeConstSpan(kTestInput0Tensor, kTestInput0Size));
  }
  {
    TensorBuffer cpu_buffer =
        TensorBuffer::WrapCObject(input_buffers[1], OwnHandle::kNo);
    cpu_buffer.Write<float>(
        absl::MakeConstSpan(kTestInput1Tensor, kTestInput1Size));
  }

  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<LiteRtTensorBuffer> output_buffers,
      CreateOutputBuffersFromRequirements(env_ptr, *model, signature_key,
                                          *compiled_model));

  bool async = false;
  auto run_res =
      compiled_model->Run(signature_key, input_buffers, output_buffers, async);
  EXPECT_TRUE(run_res.HasValue()) << run_res.Error().Message();

  for (auto& buf : input_buffers) {
    LiteRtDestroyTensorBuffer(buf);
  }
  for (auto& buf : output_buffers) {
    LiteRtDestroyTensorBuffer(buf);
  }
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

TEST(CompiledModelTest, HostMemoryUndersizedFallsBackToCpuAllocation) {
  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                              LiteRtEnvironmentT::CreateWithOptions({}));
  LiteRtEnvironmentT* env_ptr = env.release();

  LITERT_ASSERT_OK_AND_ASSIGN(flatbuffers::DetachedBuffer model_buffer,
                              BuildMultiSignatureDispatchModel());
  LiteRtModel model;
  ASSERT_EQ(LiteRtCreateModelFromBuffer(env_ptr, model_buffer.data(),
                                        model_buffer.size(), &model),
            kLiteRtStatusOk);

  absl::Span<LiteRtSignature> signatures = model->Signatures();
  ASSERT_EQ(signatures.size(), 2);
  absl::string_view signature_key = signatures[0]->Key();

  LiteRtOptions jit_compilation_options;
  ASSERT_EQ(LiteRtCreateOptions(&jit_compilation_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(jit_compilation_options,
                                                 kLiteRtHwAcceleratorCpu),
            kLiteRtStatusOk);
  TfLiteRegistration dispatch_op_reg{};
  dispatch_op_reg.builtin_code = kTfLiteBuiltinCustom;
  dispatch_op_reg.custom_name = internal::kLiteRtDispatchOpCustomName.data();
  dispatch_op_reg.prepare = [](TfLiteContext*, TfLiteNode*) {
    return kTfLiteOk;
  };
  dispatch_op_reg.invoke = [](TfLiteContext*, TfLiteNode*) {
    return kTfLiteOk;
  };
  jit_compilation_options->custom_tflite_op_registrations.push_back(
      &dispatch_op_reg);
  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtCompiledModelT::Ptr compiled_model,
      LiteRtCompiledModelT::Create(env_ptr, model, jit_compilation_options));
  LiteRtDestroyOptions(jit_compilation_options);

  LITERT_ASSERT_OK_AND_ASSIGN(auto interp,
                              GetInterpreter(compiled_model.get()));
  auto* output_tensor0 = interp->output_tensor(0);
  ASSERT_NE(output_tensor0, nullptr);

  // Delegate requires 4096 bytes and 4096 alignment (larger than packed
  // sizeof(float) * kTestOutputSize).
  LiteRtTensorBufferRequirements requirements;
  LiteRtTensorBufferType supported_types[] = {
      kLiteRtTensorBufferTypeHostMemory};
  ASSERT_EQ(LiteRtCreateTensorBufferRequirementsWithAlignment(
                /*num_supported_tensor_buffer_types=*/1, supported_types,
                /*buffer_size=*/4096,
                /*num_strides=*/0, /*strides=*/nullptr, /*alignment=*/4096,
                &requirements),
            kLiteRtStatusOk);
  ASSERT_EQ(
      compiled_model->GetBufferContext()->RegisterBufferRequirements(
          output_tensor0, LiteRtTensorBufferRequirementsPtr(requirements)),
      kLiteRtStatusOk);

  TfLiteRegistration delegate_kernel_reg = {};
  delegate_kernel_reg.builtin_code = kTfLiteBuiltinDelegate;
  delegate_kernel_reg.custom_name = "FakeDelegate";
  delegate_kernel_reg.invoke = [](TfLiteContext* context,
                                  TfLiteNode* node) -> TfLiteStatus {
    return kTfLiteOk;
  };
  TfLiteDelegate delegate = TfLiteDelegateCreate();
  delegate.data_ = &delegate_kernel_reg;
  delegate.Prepare = [](TfLiteContext* context,
                        TfLiteDelegate* delegate) -> TfLiteStatus {
    TfLiteIntArray* plan = nullptr;
    if (context->GetExecutionPlan(context, &plan) != kTfLiteOk) {
      return kTfLiteError;
    }
    return context->ReplaceNodeSubsetsWithDelegateKernels(
        context, *static_cast<TfLiteRegistration*>(delegate->data_), plan,
        delegate);
  };
  ASSERT_EQ(interp->ModifyGraphWithDelegate(&delegate), kTfLiteOk);

  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<LiteRtTensorBuffer> input_buffers,
      CreateInputBuffersFromRequirements(env_ptr, *model, signature_key,
                                         *compiled_model));

  // Allocate a 4096B-aligned buffer sized only for packed CPU bytes (< 4096).
  size_t alloc_size = sizeof(float) * kTestOutputSize + 4096;
  std::unique_ptr<void, decltype(&std::free)> raw_mem(std::malloc(alloc_size),
                                                      &std::free);
  uintptr_t aligned_addr =
      (reinterpret_cast<uintptr_t>(raw_mem.get()) + 4095) & ~uintptr_t{4095};
  void* aligned_ptr = reinterpret_cast<void*>(aligned_addr);

  auto tensor_type_expected = litert::internal::ConvertTensorType(
      reinterpret_cast<const TfLiteOpaqueTensor*>(output_tensor0));
  ASSERT_TRUE(tensor_type_expected);
  auto tensor_type = static_cast<LiteRtRankedTensorType>(*tensor_type_expected);

  LiteRtTensorBuffer small_aligned_buffer;
  ASSERT_EQ(LiteRtCreateTensorBufferFromHostMemory(
                &tensor_type, aligned_ptr, sizeof(float) * kTestOutputSize,
                nullptr, &small_aligned_buffer),
            kLiteRtStatusOk);
  std::vector<LiteRtTensorBuffer> output_buffers = {small_aligned_buffer};

  bool async = false;
  LITERT_ASSERT_OK(
      compiled_model->Run(signature_key, input_buffers, output_buffers, async));

  // Undersized HostMemory must not be registered zero-copy with the backend.
  EXPECT_FALSE(compiled_model->GetBufferContext()
                   ->GetTensorBuffer(output_tensor0)
                   .HasValue());
  EXPECT_EQ(output_tensor0->allocation_type, kTfLiteCustom);

  LiteRtDestroyTensorBuffer(small_aligned_buffer);
  for (auto& buf : input_buffers) {
    LiteRtDestroyTensorBuffer(buf);
  }
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env_ptr);
}

// BuildMultiSignatureDispatchModel() with "sig_a" changed to return its first
// input as a second output: one tensor behind an input and an output of the
// signature.
Expected<flatbuffers::DetachedBuffer> BuildPassThroughDispatchModel() {
  LITERT_ASSIGN_OR_RETURN(flatbuffers::DetachedBuffer model_buffer,
                          BuildMultiSignatureDispatchModel());
  std::unique_ptr<tflite::ModelT> tfl_model =
      tflite::UnPackModel(model_buffer.data());
  if (tfl_model == nullptr || tfl_model->subgraphs.empty() ||
      tfl_model->signature_defs.empty()) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Expected the two-signature dispatch model");
  }
  tflite::SubGraphT& subgraph = *tfl_model->subgraphs[0];
  const int32_t input = subgraph.inputs[0];
  subgraph.outputs.push_back(input);
  auto tensor_map = std::make_unique<tflite::TensorMapT>();
  tensor_map->name = subgraph.tensors[input]->name;
  tensor_map->tensor_index = input;
  tfl_model->signature_defs[0]->outputs.push_back(std::move(tensor_map));

  flatbuffers::FlatBufferBuilder builder;
  tflite::FinishModelBuffer(builder,
                            tflite::Model::Pack(builder, tfl_model.get()));
  return builder.Release();
}

// Runs of a compiled model whose tensor buffers the backend takes as they
// are: Run() registers them with it once, and again only when a run's buffers
// or what binds them have changed.
//
// The model is BuildMultiSignatureDispatchModel() under a delegate that adds
// the two inputs of a signature into its output, reading and writing the
// buffers registered for the tensors. Every tensor of a signature requires a
// host buffer of kBackendBufferBytes.
class CompiledModelBoundRunTest : public ::testing::Test {
 protected:
  // The size that the backend requires of a buffer: a host buffer this large
  // is registered with it, a smaller one is locked for the CPU instead.
  static constexpr size_t kBackendBufferBytes = 64;
  static constexpr size_t kTensorBytes = sizeof(float) * kTestOutputSize;

  void SetUp() override {
    fail_invoke_ = false;
    reregister_output_in_invoke_ = false;
  }

  void TearDown() override {
    for (LiteRtTensorBuffer buffer : buffers_) {
      LiteRtDestroyTensorBuffer(buffer);
    }
    compiled_model_.reset();
    if (model_ != nullptr) {
      LiteRtDestroyModel(model_);
    }
    if (env_ != nullptr) {
      LiteRtDestroyEnvironment(env_);
    }
  }

  // The delegate kernel: output = input 0 + input 1, of the tensors' registered
  // buffers, or of their CPU memory where a tensor has no buffer registered.
  static TfLiteStatus AddInputs(TfLiteContext* context, TfLiteNode* node) {
    if (fail_invoke_) {
      return kTfLiteError;
    }
    auto buffer_context = LiteRtExternalLiteRtBufferContextT::GetInstance(
        reinterpret_cast<TfLiteOpaqueContext*>(context));
    if (!buffer_context.HasValue() || node->inputs->size != 2 ||
        node->outputs->size != 1) {
      return kTfLiteError;
    }
    float sum[kTestOutputSize] = {};
    for (int i = 0; i < node->inputs->size; ++i) {
      TfLiteTensor* input = &context->tensors[node->inputs->data[i]];
      if (auto buffer = (*buffer_context)->GetTensorBuffer(input);
          buffer.HasValue()) {
        void* address = nullptr;
        if (LiteRtLockTensorBuffer(buffer->get(), &address,
                                   kLiteRtTensorBufferLockModeRead) !=
            kLiteRtStatusOk) {
          return kTfLiteError;
        }
        for (size_t k = 0; k < kTestOutputSize; ++k) {
          sum[k] += static_cast<const float*>(address)[k];
        }
        LiteRtUnlockTensorBuffer(buffer->get());
      } else if (input->data.f != nullptr) {
        for (size_t k = 0; k < kTestOutputSize; ++k) {
          sum[k] += input->data.f[k];
        }
      } else {
        return kTfLiteError;
      }
    }
    TfLiteTensor* output = &context->tensors[node->outputs->data[0]];
    if (auto buffer = (*buffer_context)->GetTensorBuffer(output);
        buffer.HasValue()) {
      void* address = nullptr;
      if (LiteRtLockTensorBuffer(buffer->get(), &address,
                                 kLiteRtTensorBufferLockModeWrite) !=
          kLiteRtStatusOk) {
        return kTfLiteError;
      }
      std::memcpy(address, sum, sizeof(sum));
      LiteRtUnlockTensorBuffer(buffer->get());
      if (reregister_output_in_invoke_) {
        // What a delegate that manages the tensor's buffer itself may do
        // while it runs: the tensor is bound as it was, by a new registration.
        (*buffer_context)->UnregisterTensorBuffer(output);
        (*buffer_context)->RegisterTensorBuffer(output, std::move(*buffer));
      }
    } else if (output->data.f != nullptr) {
      std::memcpy(output->data.f, sum, sizeof(sum));
    } else {
      return kTfLiteError;
    }
    return kTfLiteOk;
  }

  // Creates the compiled model, of BuildPassThroughDispatchModel() if
  // `pass_through`, and registers the backend's requirements.
  void CreateModel(bool pass_through = false) {
    LITERT_ASSERT_OK_AND_ASSIGN(LiteRtEnvironmentT::Ptr env,
                                LiteRtEnvironmentT::CreateWithOptions({}));
    env_ = env.release();
    LITERT_ASSERT_OK_AND_ASSIGN(
        model_buffer_, pass_through ? BuildPassThroughDispatchModel()
                                    : BuildMultiSignatureDispatchModel());
    ASSERT_EQ(LiteRtCreateModelFromBuffer(env_, model_buffer_.data(),
                                          model_buffer_.size(), &model_),
              kLiteRtStatusOk);
    ASSERT_EQ(model_->Signatures().size(), 2);

    LiteRtOptions options = nullptr;
    ASSERT_EQ(LiteRtCreateOptions(&options), kLiteRtStatusOk);
    ASSERT_EQ(
        LiteRtSetOptionsHardwareAccelerators(options, kLiteRtHwAcceleratorCpu),
        kLiteRtStatusOk);
    // The dispatch op keeps the signatures' tensors out of the CPU's.
    dispatch_op_.builtin_code = kTfLiteBuiltinCustom;
    dispatch_op_.custom_name = internal::kLiteRtDispatchOpCustomName.data();
    dispatch_op_.prepare = [](TfLiteContext*, TfLiteNode*) {
      return kTfLiteOk;
    };
    dispatch_op_.invoke = [](TfLiteContext*, TfLiteNode*) { return kTfLiteOk; };
    options->custom_tflite_op_registrations.push_back(&dispatch_op_);
    LITERT_ASSERT_OK_AND_ASSIGN(
        compiled_model_, LiteRtCompiledModelT::Create(env_, model_, options));
    LiteRtDestroyOptions(options);

    LITERT_ASSERT_OK_AND_ASSIGN(tflite::Interpreter * interpreter,
                                GetInterpreter(compiled_model_.get()));
    delegate_kernel_.builtin_code = kTfLiteBuiltinDelegate;
    delegate_kernel_.custom_name = "AddInputsDelegate";
    delegate_kernel_.invoke = AddInputs;
    delegate_ = TfLiteDelegateCreate();
    delegate_.data_ = &delegate_kernel_;
    delegate_.Prepare = [](TfLiteContext* context,
                           TfLiteDelegate* delegate) -> TfLiteStatus {
      TfLiteIntArray* plan = nullptr;
      if (context->GetExecutionPlan(context, &plan) != kTfLiteOk) {
        return kTfLiteError;
      }
      return context->ReplaceNodeSubsetsWithDelegateKernels(
          context, *static_cast<TfLiteRegistration*>(delegate->data_), plan,
          delegate);
    };
    ASSERT_EQ(interpreter->ModifyGraphWithDelegate(&delegate_), kTfLiteOk);

    for (size_t s = 0; s < interpreter->subgraphs_size(); ++s) {
      tflite::Subgraph* subgraph = interpreter->subgraph(s);
      for (const std::vector<int>* io :
           {&subgraph->inputs(), &subgraph->outputs()}) {
        for (int tensor_index : *io) {
          RequireBackendBuffer(subgraph->tensor(tensor_index));
        }
      }
    }
  }

  // Registers the backend's requirements of `tensor`'s buffers.
  void RequireBackendBuffer(const TfLiteTensor* tensor) {
    const LiteRtTensorBufferType supported_types[] = {
        kLiteRtTensorBufferTypeHostMemory};
    LiteRtTensorBufferRequirements requirements = nullptr;
    ASSERT_EQ(LiteRtCreateTensorBufferRequirements(
                  /*num_supported_tensor_buffer_types=*/1, supported_types,
                  kBackendBufferBytes, /*num_strides=*/0, /*strides=*/nullptr,
                  &requirements),
              kLiteRtStatusOk);
    ASSERT_EQ(compiled_model_->GetBufferContext()->RegisterBufferRequirements(
                  tensor, LiteRtTensorBufferRequirementsPtr(requirements)),
              kLiteRtStatusOk);
  }

  // Host buffers of `bytes` each for the inputs, or the outputs, of the
  // signature `key`. The fixture destroys them.
  std::vector<LiteRtTensorBuffer> NewBuffers(
      absl::string_view key, bool is_input,
      size_t bytes = kBackendBufferBytes) {
    auto created = CreateInputOutputBuffersOfType(
        env_, *model_, key, kLiteRtTensorBufferTypeHostMemory, bytes, is_input);
    EXPECT_TRUE(created.HasValue());
    if (!created.HasValue()) {
      return {};
    }
    buffers_.insert(buffers_.end(), created->begin(), created->end());
    return *created;
  }

  void Write(LiteRtTensorBuffer buffer, absl::Span<const float> values) {
    void* address = nullptr;
    ASSERT_EQ(LiteRtLockTensorBuffer(buffer, &address,
                                     kLiteRtTensorBufferLockModeWrite),
              kLiteRtStatusOk);
    std::memcpy(address, values.data(), values.size() * sizeof(float));
    ASSERT_EQ(LiteRtUnlockTensorBuffer(buffer), kLiteRtStatusOk);
  }

  std::vector<float> Read(LiteRtTensorBuffer buffer) {
    std::vector<float> values(kTestOutputSize, -1.0f);
    void* address = nullptr;
    EXPECT_EQ(LiteRtLockTensorBuffer(buffer, &address,
                                     kLiteRtTensorBufferLockModeRead),
              kLiteRtStatusOk);
    if (address != nullptr) {
      std::memcpy(values.data(), address, kTensorBytes);
      EXPECT_EQ(LiteRtUnlockTensorBuffer(buffer), kLiteRtStatusOk);
    }
    return values;
  }

  Expected<void> Run(absl::string_view key,
                     const std::vector<LiteRtTensorBuffer>& inputs,
                     const std::vector<LiteRtTensorBuffer>& outputs) {
    bool async = false;
    return compiled_model_->Run(key, inputs, outputs, async);
  }

  // The runs so far that registered their buffers.
  uint64_t Passes() const {
    return compiled_model_->buffer_registration_passes();
  }

  // The inputs and the outputs of "sig_a", with the test vectors' inputs.
  void NewSigABuffers(std::vector<LiteRtTensorBuffer>* inputs,
                      std::vector<LiteRtTensorBuffer>* outputs) {
    *inputs = NewBuffers("sig_a", /*is_input=*/true);
    *outputs = NewBuffers("sig_a", /*is_input=*/false);
    ASSERT_EQ(inputs->size(), 2);
    ASSERT_FALSE(outputs->empty());
    Write((*inputs)[0], kTestInput0Tensor);
    Write((*inputs)[1], kTestInput1Tensor);
  }

  static inline bool fail_invoke_ = false;
  static inline bool reregister_output_in_invoke_ = false;

  LiteRtEnvironmentT* env_ = nullptr;
  flatbuffers::DetachedBuffer model_buffer_;
  LiteRtModel model_ = nullptr;
  // Outlive the interpreter of compiled_model_.
  TfLiteRegistration dispatch_op_ = {};
  TfLiteRegistration delegate_kernel_ = {};
  TfLiteDelegate delegate_ = {};
  LiteRtCompiledModelT::Ptr compiled_model_;
  std::vector<LiteRtTensorBuffer> buffers_;
};

TEST_F(CompiledModelBoundRunTest, RunsOfTheSameBuffersRegisterThemOnce) {
  ASSERT_NO_FATAL_FAILURE(CreateModel());
  std::vector<LiteRtTensorBuffer> inputs, outputs;
  ASSERT_NO_FATAL_FAILURE(NewSigABuffers(&inputs, &outputs));
  EXPECT_EQ(Passes(), 0);

  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  EXPECT_EQ(Passes(), 1);
  EXPECT_THAT(Read(outputs[0]), Pointwise(FloatNear(1e-5), kTestOutputTensor));

  // The same buffers, from other vectors and with other contents.
  const std::vector<LiteRtTensorBuffer> same_inputs = inputs;
  const std::vector<LiteRtTensorBuffer> same_outputs = outputs;
  Write(inputs[0], kTestInput0Tensor_2);
  Write(inputs[1], kTestInput1Tensor_2);
  LITERT_ASSERT_OK(Run("sig_a", same_inputs, same_outputs));
  EXPECT_THAT(Read(outputs[0]),
              Pointwise(FloatNear(1e-5), kTestOutputTensor_2));
  Write(inputs[0], kTestInput0Tensor_3);
  Write(inputs[1], kTestInput1Tensor_3);
  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  EXPECT_THAT(Read(outputs[0]),
              Pointwise(FloatNear(1e-5), kTestOutputTensor_3));
  EXPECT_EQ(Passes(), 1);

  // The tensors are bound as the first run left them.
  LITERT_ASSERT_OK_AND_ASSIGN(tflite::Interpreter * interpreter,
                              GetInterpreter(compiled_model_.get()));
  const TfLiteTensor* output_tensor = interpreter->output_tensor(0);
  EXPECT_EQ(output_tensor->allocation_type, kTfLiteNonCpu);
  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtTensorBufferPtr registered,
      compiled_model_->GetBufferContext()->GetTensorBuffer(output_tensor));
  EXPECT_EQ(registered.get(), outputs[0]);
}

TEST_F(CompiledModelBoundRunTest, AReplacedBufferIsRegistered) {
  ASSERT_NO_FATAL_FAILURE(CreateModel());
  std::vector<LiteRtTensorBuffer> inputs, outputs;
  ASSERT_NO_FATAL_FAILURE(NewSigABuffers(&inputs, &outputs));
  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  ASSERT_EQ(Passes(), 1);

  // Another buffer for an input: registered once, then bound in its turn.
  std::vector<LiteRtTensorBuffer> other_inputs = inputs;
  other_inputs[0] = NewBuffers("sig_a", /*is_input=*/true)[0];
  Write(other_inputs[0], kTestInput0Tensor_2);
  LITERT_ASSERT_OK(Run("sig_a", other_inputs, outputs));
  EXPECT_EQ(Passes(), 2);
  const float expected[] = {kTestInput0Tensor_2[0] + kTestInput1Tensor[0],
                            kTestInput0Tensor_2[1] + kTestInput1Tensor[1]};
  EXPECT_THAT(Read(outputs[0]), Pointwise(FloatNear(1e-5), expected));
  LITERT_ASSERT_OK(Run("sig_a", other_inputs, outputs));
  EXPECT_EQ(Passes(), 2);

  // Another buffer for the output.
  const std::vector<LiteRtTensorBuffer> other_outputs =
      NewBuffers("sig_a", /*is_input=*/false);
  LITERT_ASSERT_OK(Run("sig_a", other_inputs, other_outputs));
  EXPECT_EQ(Passes(), 3);
  EXPECT_THAT(Read(other_outputs[0]), Pointwise(FloatNear(1e-5), expected));
  LITERT_ASSERT_OK(Run("sig_a", other_inputs, other_outputs));
  EXPECT_EQ(Passes(), 3);

  // The first buffers again are not the last run's.
  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  EXPECT_EQ(Passes(), 4);
  EXPECT_THAT(Read(outputs[0]), Pointwise(FloatNear(1e-5), kTestOutputTensor));
  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  EXPECT_EQ(Passes(), 4);
}

TEST_F(CompiledModelBoundRunTest, AResizeRegistersAgain) {
  ASSERT_NO_FATAL_FAILURE(CreateModel());
  std::vector<LiteRtTensorBuffer> inputs, outputs;
  ASSERT_NO_FATAL_FAILURE(NewSigABuffers(&inputs, &outputs));
  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  ASSERT_EQ(Passes(), 1);

  // A resize to the shape that the input has changes nothing.
  LITERT_ASSERT_OK(compiled_model_->ResizeInputTensorNonStrict(
      /*signature_index=*/0, /*input_index=*/0, kTestInput0Dimensions));
  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  EXPECT_EQ(Passes(), 1);

  // A resize to another shape and back leaves the input with the shape of its
  // buffer, and every tensor's buffer registered as it was: the next run
  // registers them all the same.
  const int other_dimensions[] = {4};
  LITERT_ASSERT_OK(compiled_model_->ResizeInputTensorNonStrict(
      /*signature_index=*/0, /*input_index=*/0, other_dimensions));
  LITERT_ASSERT_OK(compiled_model_->ResizeInputTensorNonStrict(
      /*signature_index=*/0, /*input_index=*/0, kTestInput0Dimensions));
  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  EXPECT_EQ(Passes(), 2);
  EXPECT_THAT(Read(outputs[0]), Pointwise(FloatNear(1e-5), kTestOutputTensor));
  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  EXPECT_EQ(Passes(), 2);
}

TEST_F(CompiledModelBoundRunTest, ARunOfAnotherSignatureRegistersAgain) {
  ASSERT_NO_FATAL_FAILURE(CreateModel());
  std::vector<LiteRtTensorBuffer> inputs, outputs;
  ASSERT_NO_FATAL_FAILURE(NewSigABuffers(&inputs, &outputs));
  const std::vector<LiteRtTensorBuffer> b_inputs =
      NewBuffers("sig_b", /*is_input=*/true);
  const std::vector<LiteRtTensorBuffer> b_outputs =
      NewBuffers("sig_b", /*is_input=*/false);
  ASSERT_EQ(b_inputs.size(), 2);
  ASSERT_EQ(b_outputs.size(), 1);
  Write(b_inputs[0], kTestInput0Tensor_2);
  Write(b_inputs[1], kTestInput1Tensor_2);

  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  ASSERT_EQ(Passes(), 1);

  // A run of "sig_b" that registers its buffers unbinds "sig_a".
  LITERT_ASSERT_OK(Run("sig_b", b_inputs, b_outputs));
  EXPECT_EQ(Passes(), 2);
  EXPECT_THAT(Read(b_outputs[0]),
              Pointwise(FloatNear(1e-5), kTestOutputTensor_2));
  LITERT_ASSERT_OK(Run("sig_b", b_inputs, b_outputs));
  EXPECT_EQ(Passes(), 2);

  // And a run of "sig_a" that registers its buffers unbinds "sig_b".
  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  EXPECT_EQ(Passes(), 3);
  EXPECT_THAT(Read(outputs[0]), Pointwise(FloatNear(1e-5), kTestOutputTensor));
  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  EXPECT_EQ(Passes(), 3);
  LITERT_ASSERT_OK(Run("sig_b", b_inputs, b_outputs));
  EXPECT_EQ(Passes(), 4);
}

TEST_F(CompiledModelBoundRunTest, ABufferLockedOnTheHostIsNeverBound) {
  ASSERT_NO_FATAL_FAILURE(CreateModel());
  std::vector<LiteRtTensorBuffer> inputs, outputs;
  ASSERT_NO_FATAL_FAILURE(NewSigABuffers(&inputs, &outputs));
  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  ASSERT_EQ(Passes(), 1);

  // An output buffer too small for the backend: locked and given to the CPU
  // at every run, and unlocked after it.
  const std::vector<LiteRtTensorBuffer> host_outputs =
      NewBuffers("sig_a", /*is_input=*/false, kTensorBytes);
  ASSERT_EQ(host_outputs.size(), 1);
  Write(inputs[0], kTestInput0Tensor_2);
  Write(inputs[1], kTestInput1Tensor_2);
  for (uint64_t run = 2; run <= 4; ++run) {
    LITERT_ASSERT_OK(Run("sig_a", inputs, host_outputs));
    EXPECT_EQ(Passes(), run);
    EXPECT_THAT(Read(host_outputs[0]),
                Pointwise(FloatNear(1e-5), kTestOutputTensor_2));
  }
}

TEST_F(CompiledModelBoundRunTest, ANullInputIsNeverBound) {
  ASSERT_NO_FATAL_FAILURE(CreateModel());
  std::vector<LiteRtTensorBuffer> inputs, outputs;
  ASSERT_NO_FATAL_FAILURE(NewSigABuffers(&inputs, &outputs));
  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  ASSERT_EQ(Passes(), 1);

  // The second input is left as the last run bound it.
  const std::vector<LiteRtTensorBuffer> unbound_inputs = {inputs[0], nullptr};
  Write(inputs[0], kTestInput0Tensor_2);
  const float expected[] = {kTestInput0Tensor_2[0] + kTestInput1Tensor[0],
                            kTestInput0Tensor_2[1] + kTestInput1Tensor[1]};
  for (uint64_t run = 2; run <= 4; ++run) {
    LITERT_ASSERT_OK(Run("sig_a", unbound_inputs, outputs));
    EXPECT_EQ(Passes(), run);
    EXPECT_THAT(Read(outputs[0]), Pointwise(FloatNear(1e-5), expected));
  }
}

TEST_F(CompiledModelBoundRunTest, AChangedRequirementRegistersAgain) {
  ASSERT_NO_FATAL_FAILURE(CreateModel());
  std::vector<LiteRtTensorBuffer> inputs, outputs;
  ASSERT_NO_FATAL_FAILURE(NewSigABuffers(&inputs, &outputs));
  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  ASSERT_EQ(Passes(), 1);

  LITERT_ASSERT_OK_AND_ASSIGN(tflite::Interpreter * interpreter,
                              GetInterpreter(compiled_model_.get()));
  ASSERT_NO_FATAL_FAILURE(RequireBackendBuffer(interpreter->output_tensor(0)));
  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  EXPECT_EQ(Passes(), 2);
  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  EXPECT_EQ(Passes(), 2);
  EXPECT_THAT(Read(outputs[0]), Pointwise(FloatNear(1e-5), kTestOutputTensor));
}

TEST_F(CompiledModelBoundRunTest,
       ATensorBoundThroughTwoPortsToDifferentBuffersIsNeverBound) {
  ASSERT_NO_FATAL_FAILURE(CreateModel(/*pass_through=*/true));
  std::vector<LiteRtTensorBuffer> inputs, outputs;
  ASSERT_NO_FATAL_FAILURE(NewSigABuffers(&inputs, &outputs));
  // The second output is the tensor of the first input.
  ASSERT_EQ(outputs.size(), 2);

  // Two buffers for that tensor: only the output's stays registered, and the
  // input's is the caller's alone.
  Write(outputs[1], kTestInput0Tensor);
  for (uint64_t run = 1; run <= 3; ++run) {
    LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
    EXPECT_EQ(Passes(), run);
    EXPECT_THAT(Read(outputs[0]),
                Pointwise(FloatNear(1e-5), kTestOutputTensor));
  }

  // One buffer for it through both ports is bound.
  const std::vector<LiteRtTensorBuffer> shared_outputs = {outputs[0],
                                                          inputs[0]};
  LITERT_ASSERT_OK(Run("sig_a", inputs, shared_outputs));
  EXPECT_EQ(Passes(), 4);
  LITERT_ASSERT_OK(Run("sig_a", inputs, shared_outputs));
  EXPECT_EQ(Passes(), 4);
  EXPECT_THAT(Read(outputs[0]), Pointwise(FloatNear(1e-5), kTestOutputTensor));
}

TEST_F(CompiledModelBoundRunTest, AFailedRunIsNotBound) {
  ASSERT_NO_FATAL_FAILURE(CreateModel());
  std::vector<LiteRtTensorBuffer> inputs, outputs;
  ASSERT_NO_FATAL_FAILURE(NewSigABuffers(&inputs, &outputs));

  // A run that registers its buffers and fails.
  fail_invoke_ = true;
  EXPECT_THAT(Run("sig_a", inputs, outputs),
              IsError(kLiteRtStatusErrorRuntimeFailure));
  EXPECT_EQ(Passes(), 1);
  fail_invoke_ = false;
  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  EXPECT_EQ(Passes(), 2);
  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  EXPECT_EQ(Passes(), 2);

  // A bound run that fails.
  fail_invoke_ = true;
  EXPECT_THAT(Run("sig_a", inputs, outputs),
              IsError(kLiteRtStatusErrorRuntimeFailure));
  EXPECT_EQ(Passes(), 2);
  fail_invoke_ = false;
  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  EXPECT_EQ(Passes(), 3);
  EXPECT_THAT(Read(outputs[0]), Pointwise(FloatNear(1e-5), kTestOutputTensor));
  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  EXPECT_EQ(Passes(), 3);
}

TEST_F(CompiledModelBoundRunTest, ARegistrationDuringARunLeavesItUnbound) {
  ASSERT_NO_FATAL_FAILURE(CreateModel());
  std::vector<LiteRtTensorBuffer> inputs, outputs;
  ASSERT_NO_FATAL_FAILURE(NewSigABuffers(&inputs, &outputs));

  // The delegate registers the output's buffer anew at every run.
  reregister_output_in_invoke_ = true;
  for (uint64_t run = 1; run <= 3; ++run) {
    LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
    EXPECT_EQ(Passes(), run);
  }

  // Once it no longer does, a run is bound; and the first time it does again,
  // the run after that one registers.
  reregister_output_in_invoke_ = false;
  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  EXPECT_EQ(Passes(), 4);
  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  EXPECT_EQ(Passes(), 4);
  reregister_output_in_invoke_ = true;
  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  EXPECT_EQ(Passes(), 4);
  reregister_output_in_invoke_ = false;
  LITERT_ASSERT_OK(Run("sig_a", inputs, outputs));
  EXPECT_EQ(Passes(), 5);
  EXPECT_THAT(Read(outputs[0]), Pointwise(FloatNear(1e-5), kTestOutputTensor));
}

// The registration epoch of a buffer context counts what changes a tensor's
// binding, and nothing else.
TEST_F(CompiledModelBoundRunTest, BufferContextCountsChangedRegistrations) {
  ASSERT_NO_FATAL_FAILURE(CreateModel());
  LiteRtExternalLiteRtBufferContextT* context =
      compiled_model_->GetBufferContext();
  LITERT_ASSERT_OK_AND_ASSIGN(tflite::Interpreter * interpreter,
                              GetInterpreter(compiled_model_.get()));
  const TfLiteTensor* tensor = interpreter->output_tensor(0);
  const TfLiteTensor* other_tensor = interpreter->input_tensor(0);
  const std::vector<LiteRtTensorBuffer> buffers =
      NewBuffers("sig_a", /*is_input=*/true);
  ASSERT_EQ(buffers.size(), 2);
  // A reference for the context to own.
  const auto reference = [](LiteRtTensorBuffer buffer) {
    buffer->Duplicate();
    return LiteRtTensorBufferPtr(buffer);
  };

  // A tensor's first buffer.
  uint64_t epoch = context->registration_epoch();
  ASSERT_EQ(context->RegisterTensorBuffer(tensor, reference(buffers[0])),
            kLiteRtStatusOk);
  EXPECT_EQ(context->registration_epoch(), epoch + 1);

  // The buffer that it has, again: nothing changes.
  epoch = context->registration_epoch();
  ASSERT_EQ(context->RegisterTensorBuffer(tensor, reference(buffers[0])),
            kLiteRtStatusOk);
  EXPECT_EQ(context->registration_epoch(), epoch);
  // Nor do lookups change anything.
  EXPECT_TRUE(context->GetTensorBuffer(tensor).HasValue());
  EXPECT_TRUE(context->GetBufferRequirements(tensor).HasValue());
  EXPECT_EQ(context->registration_epoch(), epoch);

  // The same buffer for another tensor, and another buffer for this one.
  ASSERT_EQ(context->RegisterTensorBuffer(other_tensor, reference(buffers[0])),
            kLiteRtStatusOk);
  EXPECT_EQ(context->registration_epoch(), epoch + 1);
  ASSERT_EQ(context->RegisterTensorBuffer(tensor, reference(buffers[1])),
            kLiteRtStatusOk);
  EXPECT_EQ(context->registration_epoch(), epoch + 2);

  // A buffer unregistered; a tensor without one has nothing to unregister.
  epoch = context->registration_epoch();
  EXPECT_EQ(context->UnregisterTensorBuffer(tensor), kLiteRtStatusOk);
  EXPECT_EQ(context->registration_epoch(), epoch + 1);
  EXPECT_EQ(context->UnregisterTensorBuffer(tensor),
            kLiteRtStatusErrorNotFound);
  EXPECT_EQ(context->registration_epoch(), epoch + 1);
  // The buffer that it had, registered after that, is a new registration.
  ASSERT_EQ(context->RegisterTensorBuffer(tensor, reference(buffers[1])),
            kLiteRtStatusOk);
  EXPECT_EQ(context->registration_epoch(), epoch + 2);

  // Requirements, for a tensor that has some as for one that has none.
  epoch = context->registration_epoch();
  ASSERT_NO_FATAL_FAILURE(RequireBackendBuffer(tensor));
  EXPECT_EQ(context->registration_epoch(), epoch + 1);

  // A buffer registered without a tensor binds nothing.
  epoch = context->registration_epoch();
  context->RegisterBuffer(buffers[0]);
  context->UnregisterBuffer(buffers[0]);
  EXPECT_EQ(context->registration_epoch(), epoch);
}

}  // namespace
}  // namespace litert
