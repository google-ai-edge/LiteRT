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
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/internal/litert_accelerator.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/options/litert_cpu_options.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/options/litert_cpu_options.h"
#include "litert/runtime/compiled_model.h"
#include "litert/test/common.h"
#include "litert/test/matchers.h"
#include "litert/test/testdata/simple_model_test_vectors.h"
#include "tflite/interpreter.h"

namespace litert {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;

constexpr absl::string_view kCpuAcceleratorName = "CpuAccelerator";
constexpr char kXnnpackDelegateKernelName[] = "TfLiteXNNPackDelegate";

// Compiles `model` for the CPU accelerator and returns the custom name of every
// node in the execution plan that has one. Delegate kernels carry a custom
// name, builtin kernels do not. `cpu_options` may be null.
Expected<std::vector<std::string>> CompileOnCpuAndListDelegateKernels(
    LiteRtEnvironment environment, LiteRtModel model, CpuOptions* cpu_options) {
  LiteRtOptions options = nullptr;
  LITERT_RETURN_IF_ERROR(LiteRtCreateOptions(&options));
  LITERT_RETURN_IF_ERROR(
      LiteRtSetOptionsHardwareAccelerators(options, kLiteRtHwAcceleratorCpu));

  if (cpu_options != nullptr) {
    const char* identifier = nullptr;
    void* payload = nullptr;
    void (*payload_deleter)(void*) = nullptr;
    LITERT_RETURN_IF_ERROR(LrtGetOpaqueCpuOptionsData(
        cpu_options->Get(), &identifier, &payload, &payload_deleter));
    LiteRtOpaqueOptions opaque_cpu_options = nullptr;
    LITERT_RETURN_IF_ERROR(LiteRtCreateOpaqueOptions(
        identifier, payload, payload_deleter, &opaque_cpu_options));
    LITERT_RETURN_IF_ERROR(LiteRtAddOpaqueOptions(options, opaque_cpu_options));
  }

  auto compiled_model =
      LiteRtCompiledModelT::Create(environment, model, options);
  LiteRtDestroyOptions(options);
  if (!compiled_model.HasValue()) {
    return compiled_model.Error();
  }

  LITERT_ASSIGN_OR_RETURN(tflite::Interpreter * interpreter,
                          GetInterpreter(compiled_model->get()));
  const auto* subgraph = interpreter->subgraph(0);
  LITERT_RETURN_IF_ERROR(subgraph != nullptr,
                         ErrorStatusBuilder::InvalidArgument());

  std::vector<std::string> delegate_kernels;
  const auto& nodes_and_registration = subgraph->nodes_and_registration();
  for (int node_index : subgraph->execution_plan()) {
    const TfLiteRegistration& registration =
        nodes_and_registration[node_index].second;
    if (registration.custom_name != nullptr) {
      delegate_kernels.emplace_back(registration.custom_name);
    }
  }
  return delegate_kernels;
}

class XnnpackAcceleratorTest : public ::testing::Test {
 protected:
  void SetUp() override {
    LITERT_ASSERT_OK(LiteRtCreateEnvironment(0, nullptr, &environment_));
    const std::string path = testing::GetTestFilePath(kModelFileName);
    LITERT_ASSERT_OK(
        LiteRtCreateModelFromFile(environment_, path.c_str(), &model_));
  }

  void TearDown() override {
    if (model_ != nullptr) {
      LiteRtDestroyModel(model_);
    }
    if (environment_ != nullptr) {
      LiteRtDestroyEnvironment(environment_);
    }
  }

  LiteRtEnvironment environment_ = nullptr;
  LiteRtModel model_ = nullptr;
};

TEST_F(XnnpackAcceleratorTest, IsRegisteredWhenEnvironmentIsCreated) {
  LiteRtParamIndex num_accelerators = 0;
  LITERT_ASSERT_OK(LiteRtGetNumAccelerators(environment_, &num_accelerators));

  LiteRtAccelerator cpu_accelerator = nullptr;
  for (LiteRtParamIndex i = 0; i < num_accelerators; ++i) {
    LiteRtAccelerator accelerator = nullptr;
    LITERT_ASSERT_OK(LiteRtGetAccelerator(environment_, i, &accelerator));
    const char* name = nullptr;
    LITERT_ASSERT_OK(LiteRtGetAcceleratorName(accelerator, &name));
    if (kCpuAcceleratorName == name) {
      cpu_accelerator = accelerator;
      break;
    }
  }
  ASSERT_NE(cpu_accelerator, nullptr);

  LiteRtHwAcceleratorSet supported_hardware = kLiteRtHwAcceleratorNone;
  LITERT_ASSERT_OK(LiteRtGetAcceleratorHardwareSupport(cpu_accelerator,
                                                       &supported_hardware));
  EXPECT_EQ(supported_hardware, kLiteRtHwAcceleratorCpu);

  bool does_jit_compilation = false;
  LITERT_ASSERT_OK(LiteRtIsAcceleratorDelegateResponsibleForJitCompilation(
      cpu_accelerator, &does_jit_compilation));
  EXPECT_TRUE(does_jit_compilation);
}

TEST_F(XnnpackAcceleratorTest, DefaultOptionsDelegateToXnnpack) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<std::string> delegate_kernels,
      CompileOnCpuAndListDelegateKernels(environment_, model_,
                                         /*cpu_options=*/nullptr));
  EXPECT_THAT(delegate_kernels, ElementsAre(kXnnpackDelegateKernelName));
}

TEST_F(XnnpackAcceleratorTest, DelegateKernelModeDelegatesToXnnpack) {
  LITERT_ASSERT_OK_AND_ASSIGN(CpuOptions cpu_options, CpuOptions::Create());
  LITERT_ASSERT_OK(cpu_options.SetKernelMode(kLiteRtCpuKernelModeDelegate));
  LITERT_ASSERT_OK(cpu_options.SetNumThreads(2));

  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<std::string> delegate_kernels,
      CompileOnCpuAndListDelegateKernels(environment_, model_, &cpu_options));
  EXPECT_THAT(delegate_kernels, ElementsAre(kXnnpackDelegateKernelName));
}

TEST_F(XnnpackAcceleratorTest, BuiltinKernelModeDoesNotCreateDelegate) {
  LITERT_ASSERT_OK_AND_ASSIGN(CpuOptions cpu_options, CpuOptions::Create());
  LITERT_ASSERT_OK(cpu_options.SetKernelMode(kLiteRtCpuKernelModeBuiltin));

  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<std::string> delegate_kernels,
      CompileOnCpuAndListDelegateKernels(environment_, model_, &cpu_options));
  EXPECT_THAT(delegate_kernels, IsEmpty());
}

TEST_F(XnnpackAcceleratorTest, ReferenceKernelModeDoesNotCreateDelegate) {
  LITERT_ASSERT_OK_AND_ASSIGN(CpuOptions cpu_options, CpuOptions::Create());
  LITERT_ASSERT_OK(cpu_options.SetKernelMode(kLiteRtCpuKernelModeReference));

  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<std::string> delegate_kernels,
      CompileOnCpuAndListDelegateKernels(environment_, model_, &cpu_options));
  EXPECT_THAT(delegate_kernels, IsEmpty());
}

}  // namespace
}  // namespace litert
