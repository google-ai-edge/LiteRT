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
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/internal/litert_dispatch_delegate.h"
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_profiler_types.h"
#include "litert/cc/internal/litert_compiled_model_next.h"
#include "litert/cc/litert_common.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_environment_options.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "litert/runtime/dispatch/dispatch_delegate_kernel.h"
#include "litert/test/common.h"
#include "litert/test/matchers.h"
#include "litert/vendors/c/litert_dispatch.h"

namespace litert {
namespace {

TEST(DispatchDelegateTest, SwapInputTensorBufferBetweenInvocations) {
  // 1. Setup Environment
  const auto litert_libs_path =
      litert::testing::GetLiteRtPath("vendors/examples");
  const std::vector<litert::EnvironmentOptions::Option> environment_options = {
      litert::EnvironmentOptions::Option{
          litert::EnvironmentOptions::Tag::kDispatchLibraryDir,
          litert_libs_path,
      },
      litert::EnvironmentOptions::Option{
          litert::EnvironmentOptions::Tag::kCompilerPluginLibraryDir,
          litert_libs_path,
      },
  };
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, litert::Environment::Create(litert::EnvironmentOptions(
                    absl::MakeConstSpan(environment_options))));

  // 2. Load Model
  std::string model_path = litert::testing::GetTestFilePath("one_mul.tflite");

  // 3. Create CompiledModel
  // This handles plugin loading, application, compilation, and delegate
  // creation.
  LITERT_ASSERT_OK_AND_ASSIGN(auto compilation_options, Options::Create());
  LITERT_ASSERT_OK(compilation_options.SetHardwareAccelerators(
      litert::HwAccelerators::kNpu));

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compiled_model,
      CompiledModelNext::Create(env, model_path, compilation_options));

  // 4. Prepare for Execution
  LITERT_ASSERT_OK_AND_ASSIGN(auto input_names,
                              compiled_model.GetSignatureInputNames());
  ASSERT_THAT(input_names, ::testing::Not(::testing::IsEmpty()));

  absl::flat_hash_map<absl::string_view, TensorBuffer> input_map;
  for (auto input_name : input_names) {
    LITERT_ASSERT_OK_AND_ASSIGN(auto input_buffer,
                                compiled_model.CreateInputBuffer(input_name));
    input_map[input_name] = std::move(input_buffer);
  }

  LITERT_ASSERT_OK_AND_ASSIGN(auto output_names,
                              compiled_model.GetSignatureOutputNames());
  absl::flat_hash_map<absl::string_view, TensorBuffer> output_map;
  for (auto output_name : output_names) {
    LITERT_ASSERT_OK_AND_ASSIGN(auto output_buffer,
                                compiled_model.CreateOutputBuffer(output_name));
    output_map[output_name] = std::move(output_buffer);
  }

  // 5. Run (First Invocation)
  LITERT_ASSERT_OK(compiled_model.Run(input_map, output_map));

  // 6. Swap Input Buffer
  // Create a NEW buffer for the same input tensor.
  auto input_name = input_names[0];
  LITERT_ASSERT_OK_AND_ASSIGN(auto new_input_buffer,
                              compiled_model.CreateInputBuffer(input_name));

  // Replace the buffer in the map.
  input_map[input_name] = std::move(new_input_buffer);

  // 7. Run (Second Invocation)
  // The delegate should detect the buffer change, safely release the old
  // buffer, and adopt the new one for execution.
  LITERT_ASSERT_OK(compiled_model.Run(input_map, output_map));
}

TEST(DispatchDelegateTest, PerRunOptionsPlumbedToDispatch) {
  // 1. Setup Environment
  const auto litert_libs_path =
      litert::testing::GetLiteRtPath("vendors/examples");
  const std::vector<litert::EnvironmentOptions::Option> environment_options = {
      litert::EnvironmentOptions::Option{
          litert::EnvironmentOptions::Tag::kDispatchLibraryDir,
          litert_libs_path,
      },
      litert::EnvironmentOptions::Option{
          litert::EnvironmentOptions::Tag::kCompilerPluginLibraryDir,
          litert_libs_path,
      },
  };
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, litert::Environment::Create(litert::EnvironmentOptions(
                    absl::MakeConstSpan(environment_options))));

  // 2. Load Model
  std::string model_path = litert::testing::GetTestFilePath("one_mul.tflite");

  // 3. Create CompiledModel (NPU via example dispatch)
  LITERT_ASSERT_OK_AND_ASSIGN(auto compilation_options, Options::Create());
  LITERT_ASSERT_OK(compilation_options.SetHardwareAccelerators(
      litert::HwAccelerators::kNpu));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compiled_model,
      CompiledModelNext::Create(env, model_path, compilation_options));

  // 4. Prepare buffers
  LITERT_ASSERT_OK_AND_ASSIGN(auto input_names,
                              compiled_model.GetSignatureInputNames());
  ASSERT_THAT(input_names, ::testing::Not(::testing::IsEmpty()));
  absl::flat_hash_map<absl::string_view, TensorBuffer> input_map;
  for (auto input_name : input_names) {
    LITERT_ASSERT_OK_AND_ASSIGN(auto input_buffer,
                                compiled_model.CreateInputBuffer(input_name));
    input_map[input_name] = std::move(input_buffer);

    LITERT_ASSERT_OK_AND_ASSIGN(auto input_type,
                                compiled_model.GetInputTensorType(input_name));
    LITERT_ASSERT_OK_AND_ASSIGN(const size_t input_bytes, input_type.Bytes());
    const size_t num_floats = input_bytes / sizeof(float);
    std::vector<float> input_data(num_floats, 3.0f);
    LITERT_ASSERT_OK(
        input_map[input_name].Write(absl::MakeConstSpan(input_data)));
  }

  LITERT_ASSERT_OK_AND_ASSIGN(auto output_names,
                              compiled_model.GetSignatureOutputNames());
  ASSERT_THAT(output_names, ::testing::Not(::testing::IsEmpty()));
  absl::flat_hash_map<absl::string_view, TensorBuffer> output_map;
  for (auto output_name : output_names) {
    LITERT_ASSERT_OK_AND_ASSIGN(auto output_buffer,
                                compiled_model.CreateOutputBuffer(output_name));
    output_map[output_name] = std::move(output_buffer);
  }

  // 5. Run without per-run options.
  LITERT_ASSERT_OK(compiled_model.Run(input_map, output_map));

  auto output_name = output_names[0];
  LITERT_ASSERT_OK_AND_ASSIGN(auto output_type,
                              compiled_model.GetOutputTensorType(output_name));
  LITERT_ASSERT_OK_AND_ASSIGN(const size_t output_bytes, output_type.Bytes());
  const size_t num_out_floats = output_bytes / sizeof(float);
  std::vector<float> baseline(num_out_floats);
  LITERT_ASSERT_OK(output_map[output_name].Read(absl::MakeSpan(baseline)));

  // 6. Run with per-run options. The example dispatch scales outputs by 2 when
  // the per-run accelerator set contains CPU.
  LITERT_ASSERT_OK_AND_ASSIGN(auto run_options, Options::Create());
  LITERT_ASSERT_OK(
      run_options.SetHardwareAccelerators(litert::HwAccelerators::kCpu));

  LITERT_ASSERT_OK(compiled_model.Run(input_map, output_map, &run_options));
  std::vector<float> scaled(num_out_floats);
  LITERT_ASSERT_OK(output_map[output_name].Read(absl::MakeSpan(scaled)));

  ASSERT_EQ(scaled.size(), baseline.size());
  for (size_t i = 0; i < scaled.size(); ++i) {
    EXPECT_FLOAT_EQ(scaled[i], baseline[i] * 2.0f);
  }
}

TEST(DispatchDelegateTest, GetHooksNullDelegateReturnsError) {
  LiteRtHook hook = nullptr;
  void* user_data = nullptr;
  EXPECT_EQ(LiteRtDispatchDelegateGetHooks(nullptr, &hook, &user_data),
            kLiteRtStatusErrorInvalidArgument);
}

TEST(DispatchDelegateTest, InitializeDispatchApiWithDebugLoggingDoesNotCrash) {
  LiteRtLogSeverity old_severity;
  LITERT_ASSERT_OK(
      LiteRtGetMinLoggerSeverity(LiteRtGetDefaultLogger(), &old_severity));
  LITERT_ASSERT_OK(LiteRtSetMinLoggerSeverity(LiteRtGetDefaultLogger(),
                                              kLiteRtLogSeverityDebug));

  const auto litert_libs_path =
      litert::testing::GetLiteRtPath("vendors/examples");
  const std::vector<litert::EnvironmentOptions::Option> environment_options = {
      litert::EnvironmentOptions::Option{
          litert::EnvironmentOptions::Tag::kDispatchLibraryDir,
          litert_libs_path,
      },
      litert::EnvironmentOptions::Option{
          litert::EnvironmentOptions::Tag::kCompilerPluginLibraryDir,
          litert_libs_path,
      },
  };
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, litert::Environment::Create(litert::EnvironmentOptions(
                    absl::MakeConstSpan(environment_options))));

  std::string model_path = litert::testing::GetTestFilePath("one_mul.tflite");

  LITERT_ASSERT_OK_AND_ASSIGN(auto compilation_options, Options::Create());
  LITERT_ASSERT_OK(compilation_options.SetHardwareAccelerators(
      litert::HwAccelerators::kNpu));

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compiled_model,
      CompiledModelNext::Create(env, model_path, compilation_options));

  LITERT_ASSERT_OK(
      LiteRtSetMinLoggerSeverity(LiteRtGetDefaultLogger(), old_severity));
}

TEST(DispatchDelegateTest,
     DispatchApiDefensivelyClearsOutputsOnInvalidInputOrFailure) {
  EXPECT_EQ(LiteRtDispatchGetVendorId(nullptr),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LiteRtDispatchGetBuildId(nullptr),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LiteRtDispatchGetCapabilities(nullptr),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LiteRtDispatchDeviceContextCreate(nullptr, nullptr, nullptr),
            kLiteRtStatusErrorInvalidArgument);

  const char* dummy_ptr = reinterpret_cast<const char*>(0xdeadbeef);
  const char* vendor_id = dummy_ptr;
  (void)LiteRtDispatchGetVendorId(&vendor_id);
  EXPECT_NE(vendor_id, dummy_ptr);

  const char* build_id = dummy_ptr;
  (void)LiteRtDispatchGetBuildId(&build_id);
  EXPECT_NE(build_id, dummy_ptr);

  int capabilities = 0x12345678;
  (void)LiteRtDispatchGetCapabilities(&capabilities);
  EXPECT_NE(capabilities, 0x12345678);

  LiteRtDispatchDeviceContext dummy_ctx =
      reinterpret_cast<LiteRtDispatchDeviceContext>(0xdeadbeef);
  LiteRtDispatchDeviceContext device_context = dummy_ctx;
  if (LiteRtDispatchDeviceContextCreate(nullptr, nullptr, &device_context) ==
      kLiteRtStatusOk) {
    EXPECT_NE(device_context, dummy_ctx);
    if (device_context) {
      LiteRtDispatchDeviceContextDestroy(device_context);
    }
  } else {
    EXPECT_EQ(device_context, nullptr);
  }
}

TEST(DispatchDelegateTest, InvocationContextGetGraphValidation) {
  EXPECT_EQ(LiteRtDispatchInvocationContextGetGraph(nullptr, nullptr),
            kLiteRtStatusErrorInvalidArgument);

  LiteRtDispatchGraph graph = nullptr;
  EXPECT_EQ(LiteRtDispatchInvocationContextGetGraph(nullptr, &graph),
            kLiteRtStatusErrorInvalidArgument);

  auto dummy_context =
      reinterpret_cast<LiteRtDispatchInvocationContext>(0x1234);
  EXPECT_EQ(LiteRtDispatchInvocationContextGetGraph(dummy_context, nullptr),
            kLiteRtStatusErrorInvalidArgument);

  // If no graph interface is supported or loaded, returns unsupported.
  EXPECT_EQ(LiteRtDispatchInvocationContextGetGraph(dummy_context, &graph),
            kLiteRtStatusErrorUnsupported);
}

TEST(DispatchDelegateTest, MultipleEnvironmentReinitialization) {
  const auto litert_libs_path =
      litert::testing::GetLiteRtPath("vendors/examples");
  const std::vector<litert::EnvironmentOptions::Option> environment_options = {
      litert::EnvironmentOptions::Option{
          litert::EnvironmentOptions::Tag::kDispatchLibraryDir,
          litert_libs_path,
      },
  };
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env1, litert::Environment::Create(litert::EnvironmentOptions(
                     absl::MakeConstSpan(environment_options))));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env2, litert::Environment::Create(litert::EnvironmentOptions(
                     absl::MakeConstSpan(environment_options))));
  EXPECT_NE(env1.Get(), nullptr);
  EXPECT_NE(env2.Get(), nullptr);
}

// The evaluations so far, of the dispatch delegate's kernels, that allocated
// and attached their tensor buffers rather than run with the ones bound.
uint64_t BindingPasses() {
  return internal::DispatchDelegateKernel::NumBindingPassesForTesting();
}

// one_mul.tflite (output = input0 * input1) compiled for the example dispatch,
// with a buffer for each of its inputs and its output: one kernel, which binds
// the buffers that a run gives it and runs later ones with them as bound.
class DispatchDelegateBindingTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto litert_libs_path =
        litert::testing::GetLiteRtPath("vendors/examples");
    const std::vector<litert::EnvironmentOptions::Option> environment_options =
        {
            litert::EnvironmentOptions::Option{
                litert::EnvironmentOptions::Tag::kDispatchLibraryDir,
                litert_libs_path,
            },
            litert::EnvironmentOptions::Option{
                litert::EnvironmentOptions::Tag::kCompilerPluginLibraryDir,
                litert_libs_path,
            },
    };
    LITERT_ASSERT_OK_AND_ASSIGN(
        env_, litert::Environment::Create(litert::EnvironmentOptions(
                  absl::MakeConstSpan(environment_options))));
    LITERT_ASSERT_OK_AND_ASSIGN(auto compilation_options, Options::Create());
    LITERT_ASSERT_OK(compilation_options.SetHardwareAccelerators(
        litert::HwAccelerators::kNpu));
    LITERT_ASSERT_OK_AND_ASSIGN(
        compiled_model_,
        CompiledModelNext::Create(
            *env_, litert::testing::GetTestFilePath("one_mul.tflite"),
            compilation_options));

    LITERT_ASSERT_OK_AND_ASSIGN(input_names_,
                                compiled_model_->GetSignatureInputNames());
    ASSERT_EQ(input_names_.size(), 2);
    for (auto input_name : input_names_) {
      LITERT_ASSERT_OK_AND_ASSIGN(
          auto input, compiled_model_->CreateInputBuffer(input_name));
      inputs_.push_back(std::move(input));
    }
    LITERT_ASSERT_OK_AND_ASSIGN(auto output_names,
                                compiled_model_->GetSignatureOutputNames());
    ASSERT_EQ(output_names.size(), 1);
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto output, compiled_model_->CreateOutputBuffer(output_names[0]));
    outputs_.push_back(std::move(output));
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto output_type,
        compiled_model_->GetOutputTensorType(output_names[0]));
    LITERT_ASSERT_OK_AND_ASSIGN(const size_t output_bytes, output_type.Bytes());
    num_elements_ = output_bytes / sizeof(float);
  }

  // Fills `buffer` with `value`.
  void Fill(TensorBuffer& buffer, float value) {
    const std::vector<float> data(num_elements_, value);
    LITERT_ASSERT_OK(buffer.Write(absl::MakeConstSpan(data)));
  }

  // Runs the model on inputs filled with `a` and with `b`, and expects their
  // product in the output.
  void RunAndExpectProduct(float a, float b) {
    ASSERT_NO_FATAL_FAILURE(Fill(inputs_[0], a));
    ASSERT_NO_FATAL_FAILURE(Fill(inputs_[1], b));
    LITERT_ASSERT_OK(compiled_model_->Run(inputs_, outputs_));
    std::vector<float> output(num_elements_);
    LITERT_ASSERT_OK(outputs_[0].Read(absl::MakeSpan(output)));
    EXPECT_THAT(output, ::testing::Each(::testing::FloatEq(a * b)));
  }

  std::optional<Environment> env_;
  std::optional<CompiledModelNext> compiled_model_;
  std::vector<absl::string_view> input_names_;
  std::vector<TensorBuffer> inputs_;
  std::vector<TensorBuffer> outputs_;
  size_t num_elements_ = 0;
};

TEST_F(DispatchDelegateBindingTest, RunsOfTheSameBuffersBindThemOnce) {
  const uint64_t before = BindingPasses();
  ASSERT_NO_FATAL_FAILURE(RunAndExpectProduct(2.0f, 3.0f));
  EXPECT_GT(BindingPasses(), before);
  ASSERT_NO_FATAL_FAILURE(RunAndExpectProduct(3.0f, 4.0f));

  const uint64_t bound = BindingPasses();
  ASSERT_NO_FATAL_FAILURE(RunAndExpectProduct(4.0f, 5.0f));
  ASSERT_NO_FATAL_FAILURE(RunAndExpectProduct(5.0f, 6.0f));
  ASSERT_NO_FATAL_FAILURE(RunAndExpectProduct(6.0f, 7.0f));
  EXPECT_EQ(BindingPasses(), bound);
}

TEST_F(DispatchDelegateBindingTest, AReplacedBufferIsBoundAgain) {
  ASSERT_NO_FATAL_FAILURE(RunAndExpectProduct(2.0f, 3.0f));
  ASSERT_NO_FATAL_FAILURE(RunAndExpectProduct(2.0f, 3.0f));
  const uint64_t bound = BindingPasses();

  // Another buffer for the first input.
  LITERT_ASSERT_OK_AND_ASSIGN(
      inputs_[0], compiled_model_->CreateInputBuffer(input_names_[0]));
  ASSERT_NO_FATAL_FAILURE(RunAndExpectProduct(4.0f, 3.0f));
  EXPECT_EQ(BindingPasses(), bound + 1);
  // The buffer that it replaced awaits its unregistration, which the next
  // evaluation has to see to.
  ASSERT_NO_FATAL_FAILURE(RunAndExpectProduct(5.0f, 3.0f));
  EXPECT_EQ(BindingPasses(), bound + 2);
  ASSERT_NO_FATAL_FAILURE(RunAndExpectProduct(6.0f, 3.0f));
  ASSERT_NO_FATAL_FAILURE(RunAndExpectProduct(7.0f, 3.0f));
  EXPECT_EQ(BindingPasses(), bound + 2);

  // Another buffer for the output.
  LITERT_ASSERT_OK_AND_ASSIGN(auto output_names,
                              compiled_model_->GetSignatureOutputNames());
  LITERT_ASSERT_OK_AND_ASSIGN(
      outputs_[0], compiled_model_->CreateOutputBuffer(output_names[0]));
  ASSERT_NO_FATAL_FAILURE(RunAndExpectProduct(8.0f, 3.0f));
  EXPECT_EQ(BindingPasses(), bound + 3);
  ASSERT_NO_FATAL_FAILURE(RunAndExpectProduct(9.0f, 3.0f));
  EXPECT_EQ(BindingPasses(), bound + 4);
  ASSERT_NO_FATAL_FAILURE(RunAndExpectProduct(10.0f, 3.0f));
  EXPECT_EQ(BindingPasses(), bound + 4);
}

TEST_F(DispatchDelegateBindingTest, APreparedKernelBindsAgain) {
  ASSERT_NO_FATAL_FAILURE(RunAndExpectProduct(2.0f, 3.0f));
  ASSERT_NO_FATAL_FAILURE(RunAndExpectProduct(2.0f, 3.0f));
  const uint64_t bound = BindingPasses();

  // A resize of an input and back: the tensors have the shapes and the
  // buffers that they had, and the kernel is prepared anew.
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto input_type, compiled_model_->GetInputTensorType(input_names_[0]));
  const std::vector<int> dimensions(input_type.Layout().Dimensions().begin(),
                                    input_type.Layout().Dimensions().end());
  std::vector<int> other_dimensions = dimensions;
  ASSERT_FALSE(other_dimensions.empty());
  other_dimensions.back() *= 2;
  LITERT_ASSERT_OK(compiled_model_->ResizeInputTensorNonStrict(
      /*signature_index=*/0, /*input_index=*/0, other_dimensions));
  LITERT_ASSERT_OK(compiled_model_->ResizeInputTensorNonStrict(
      /*signature_index=*/0, /*input_index=*/0, dimensions));
  ASSERT_NO_FATAL_FAILURE(RunAndExpectProduct(4.0f, 3.0f));
  EXPECT_GT(BindingPasses(), bound);

  ASSERT_NO_FATAL_FAILURE(RunAndExpectProduct(5.0f, 3.0f));
  const uint64_t bound_again = BindingPasses();
  ASSERT_NO_FATAL_FAILURE(RunAndExpectProduct(6.0f, 3.0f));
  EXPECT_EQ(BindingPasses(), bound_again);
}

}  // namespace
}  // namespace litert
