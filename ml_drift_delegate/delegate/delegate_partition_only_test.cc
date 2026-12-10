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

// Tests of `MlDriftDelegateOptions::partition_only`, which only the WebGPU
// delegate supports.
//
// They must pass on hosts without a GPU, hence the test target has no GPU
// requirement.

#include <memory>
#include <utility>

#include "testing/base/public/gunit.h"
#include "litert/c/litert_common.h"
#include "litert/cc/litert_common.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_options.h"
#include "litert/test/common.h"
#include "ml_drift_delegate/delegate/delegate_options.h"
#include "ml_drift_delegate/delegate/delegate_types.h"
#include "ml_drift_delegate/delegate/delegate_webgpu.h"
#include "tflite/builtin_ops.h"
#include "tflite/c/common.h"
#include "tflite/interpreter.h"
#include "tflite/interpreter_builder.h"
#include "tflite/kernels/register.h"
#include "tflite/model_builder.h"

namespace litert::ml_drift {
namespace {

// A single ADD.
constexpr char kFullyDelegatedModel[] = "simple_add_op.tflite";
// Two ADDs and a CAST from int64, which ML Drift doesn't support.
constexpr char kPartiallyDelegatedModel[] = "simple_cast_and_add_op.tflite";

TEST(DelegatePartitionOnlyTest, DelegateNeedsNoGpu) {
  // The delegate gets neither a LiteRT environment nor a runtime context,
  // which it needs to set up a GPU.
  auto options = MlDriftWebGpuDelegateDefaultOptionsPtr();
  options->partition_only = true;
  TfLiteDelegatePtr delegate =
      CreateMlDriftWebGpuDelegate(std::move(options), /*env=*/nullptr);
  ASSERT_NE(delegate, nullptr);

  auto model = tflite::FlatBufferModel::BuildFromFile(
      litert::testing::GetTestFilePath(kFullyDelegatedModel).c_str());
  ASSERT_TRUE(model);
  std::unique_ptr<tflite::Interpreter> interpreter;
  ASSERT_EQ(
      tflite::InterpreterBuilder(
          *model,
          tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates())(
          &interpreter),
      kTfLiteOk);
  ASSERT_EQ(interpreter->ModifyGraphWithDelegate(std::move(delegate)),
            kTfLiteOk);

  // The only node of the model is replaced with a delegate node...
  ASSERT_EQ(interpreter->execution_plan().size(), 1);
  const TfLiteRegistration& registration =
      interpreter->node_and_registration(interpreter->execution_plan()[0])
          ->second;
  EXPECT_EQ(registration.builtin_code, kTfLiteBuiltinDelegate);
  EXPECT_STREQ(registration.custom_name, "LITERT_WEBGPU");

  // ... which has no kernel.
  EXPECT_EQ(interpreter->AllocateTensors(), kTfLiteOk);
  EXPECT_EQ(interpreter->Invoke(), kTfLiteError);
}

// TFLite reads the hint from the delegate's flags before it lets the delegate
// partition a graph with dynamic tensors.
TEST(DelegatePartitionOnlyTest, DelegateKeepsFullyDelegatedHint) {
  for (bool hint : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "hint=" << hint);
    auto options = MlDriftWebGpuDelegateDefaultOptionsPtr();
    options->partition_only = true;
    options->hint_fully_delegated_to_single_delegate = hint;
    TfLiteDelegatePtr delegate =
        CreateMlDriftWebGpuDelegate(std::move(options), /*env=*/nullptr);
    ASSERT_NE(delegate, nullptr);
    EXPECT_EQ((delegate->flags &
               kTfLiteDelegateFlagsHintFullyDelegatedToSingleDelegate) != 0,
              hint);
  }
}

// Through the LiteRT API, with the linked WebGPU accelerator.
TEST(DelegatePartitionOnlyTest, CompiledModelTellsWhetherFullyDelegated) {
  auto env = litert::Environment::Create({});
  ASSERT_TRUE(env);

  // Each of the two pipelines has its own way to partition the graph.
  for (bool use_ir_model : {false, true}) {
    for (const auto& [model, fully_delegated] :
         {std::pair{kFullyDelegatedModel, true},
          std::pair{kPartiallyDelegatedModel, false}}) {
      SCOPED_TRACE(::testing::Message()
                   << model << ", use_ir_model=" << use_ir_model);
      auto options = litert::Options::Create();
      ASSERT_TRUE(options);
      // The CPU takes the nodes that can't be delegated to the GPU.
      ASSERT_TRUE(options->SetHardwareAccelerators(
          litert::HwAccelerators::kGpu | litert::HwAccelerators::kCpu));
      auto gpu_options = options->GetGpuOptions();
      ASSERT_TRUE(gpu_options);
      ASSERT_EQ(gpu_options->SetPartitionOnly(true), kLiteRtStatusOk);
      ASSERT_EQ(gpu_options->SetUseIrModel(use_ir_model), kLiteRtStatusOk);

      auto compiled_model = litert::CompiledModel::Create(
          *env, litert::testing::GetTestFilePath(model), *options);
      ASSERT_TRUE(compiled_model) << compiled_model.Error().Message();
      auto non_cpu_fully_accelerated =
          compiled_model->IsNonCpuFullyAccelerated();
      ASSERT_TRUE(non_cpu_fully_accelerated);
      EXPECT_EQ(*non_cpu_fully_accelerated, fully_delegated);
    }
  }
}

}  // namespace
}  // namespace litert::ml_drift
