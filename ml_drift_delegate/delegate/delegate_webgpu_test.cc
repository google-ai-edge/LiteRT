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

#include "ml_drift_delegate/delegate/delegate_webgpu.h"

#include <array>
#include <atomic>
#include <cstring>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/debugging/leak_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "ml_drift/common/executor.h"  // from @ml_drift
#include "ml_drift/webgpu/compute_pipeline_cache.h"  // from @ml_drift
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_environment.h"
#include "litert/cc/litert_expected.h"
#include "litert/runtime/external_litert_buffer_context.h"
#include "litert/runtime/tensor_identifier.h"
#include "litert/runtime/tfl_utils.h"
#include "ml_drift_delegate/delegate/delegate_data.h"
#include "ml_drift_delegate/delegate/delegate_options.h"
#include "ml_drift_delegate/delegate/delegate_types.h"
#include "ml_drift_delegate/delegate/gpu_backend_webgpu.h"
#include "third_party/odml/litert/tensor/arithmetic.h"
#include "third_party/odml/litert/tensor/backends/tflite/arithmetic_tflite.h"
#include "third_party/odml/litert/tensor/backends/tflite/tflite_flatbuffer_conversion.h"
#include "third_party/odml/litert/tensor/datatypes.h"
#include "third_party/odml/litert/tensor/tensor.h"
#include "tflite/c/common.h"
#include "tflite/interpreter.h"
#include "tflite/interpreter_builder.h"
#include "tflite/kernels/register.h"
#include "tflite/model_builder.h"

namespace litert::ml_drift {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::FloatNear;
using ::testing::Pointwise;

// Builds a minimal single-op TFLite ADD model taking two float32[1, 4] inputs.
absl::StatusOr<std::vector<char>> BuildAddModelBuffer() {
  using TensorTf = litert::tensor::Tensor<litert::tensor::TfLiteMixinTag>;
  using ::litert::tensor::Type;

  TensorTf lhs({.name = "lhs", .type = Type::kFP32, .shape = {1, 4}});
  TensorTf rhs({.name = "rhs", .type = Type::kFP32, .shape = {1, 4}});
  TensorTf out = litert::tensor::Add(lhs, rhs).SetName("out");

  std::vector<char> model_buffer;
  if (absl::Status status = litert::tensor::Save({out}, model_buffer);
      !status.ok()) {
    return status;
  }
  return model_buffer;
}

absl::StatusOr<std::vector<float>> RunAddModelWithDelegate(
    LiteRtEnvironment env, TfLiteDelegatePtr delegate) {
  absl::StatusOr<std::vector<char>> model_buffer = BuildAddModelBuffer();
  if (!model_buffer.ok()) {
    return model_buffer.status();
  }
  std::unique_ptr<tflite::FlatBufferModel> model =
      tflite::FlatBufferModel::BuildFromBuffer(model_buffer->data(),
                                               model_buffer->size());
  if (model == nullptr) {
    return absl::InternalError("Failed to build FlatBufferModel.");
  }

  std::unique_ptr<tflite::Interpreter> interpreter;
  if (tflite::InterpreterBuilder(
          *model, tflite::ops::builtin::BuiltinOpResolver())(&interpreter) !=
          kTfLiteOk ||
      interpreter == nullptr) {
    return absl::InternalError("Failed to build TFLite Interpreter.");
  }

  auto get_tensor_id = [&interpreter](const TfLiteOpaqueTensor* target_tensor)
      -> litert::internal::TfLiteTensorIdentifier {
    litert::Expected<litert::internal::TfLiteTensorIdentifier> tensor_id =
        litert::internal::GetTensorIdentifier(
            *interpreter, reinterpret_cast<const TfLiteTensor*>(target_tensor));
    if (!tensor_id) {
      return {-1, -1};
    }
    return *tensor_id;
  };
  LiteRtExternalLiteRtBufferContextT buffer_context(env, get_tensor_id);
  interpreter->SetExternalContext(kTfLiteLiteRtBufferContext, &buffer_context);

  if (interpreter->ModifyGraphWithDelegate(std::move(delegate)) != kTfLiteOk) {
    return absl::InternalError("ModifyGraphWithDelegate failed.");
  }
  if (interpreter->AllocateTensors() != kTfLiteOk) {
    return absl::InternalError("AllocateTensors failed.");
  }

  const std::array<float, 4> lhs = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::array<float, 4> rhs = {10.0f, 20.0f, 30.0f, 40.0f};
  float* input0 = interpreter->typed_input_tensor<float>(0);
  float* input1 = interpreter->typed_input_tensor<float>(1);
  if (input0 == nullptr || input1 == nullptr) {
    return absl::InternalError("Missing input tensor data.");
  }
  std::memcpy(input0, lhs.data(), sizeof(lhs));
  std::memcpy(input1, rhs.data(), sizeof(rhs));

  if (interpreter->Invoke() != kTfLiteOk) {
    return absl::InternalError("Interpreter Invoke failed.");
  }

  const float* output = interpreter->typed_output_tensor<float>(0);
  if (output == nullptr) {
    return absl::InternalError("Missing output tensor data.");
  }
  return std::vector<float>(output, output + 4);
}

#if !defined(__EMSCRIPTEN__)

struct TrackingExecutorState {
  std::atomic<int> scheduled_count{0};
  std::atomic<int> destroyed_count{0};
};

class TrackingExecutor : public ::ml_drift::Executor {
 public:
  explicit TrackingExecutor(TrackingExecutorState* state) : state_(state) {}
  ~TrackingExecutor() override {
    state_->destroyed_count.fetch_add(1, std::memory_order_relaxed);
  }

  void Schedule(std::function<void()> fn) override {
    state_->scheduled_count.fetch_add(1, std::memory_order_relaxed);
    fn();
  }

 private:
  TrackingExecutorState* state_;
};

::ml_drift::webgpu::ComputePipelineCache* GetComputePipelineCache(
    const TfLiteDelegatePtr& delegate) {
  auto* delegate_data =
      reinterpret_cast<MlDriftDelegateData*>(delegate->data_);
  auto* backend =
      dynamic_cast<GpuBackendWebGpu*>(delegate_data->shared_backend.get());
  return backend != nullptr ? backend->wgpu_env().GetComputePipelineCache()
                            : nullptr;
}

MlDriftDelegateOptionsPtr MakeOptions(int num_threads_to_compile) {
  MlDriftDelegateOptionsPtr options = MlDriftWebGpuDelegateDefaultOptionsPtr();
  options->runtime_context = LrtGetRuntimeContext();
  options->num_threads_to_compile = num_threads_to_compile;
  return options;
}

TEST(DelegateWebGpuTest, CompileExecutorNotCreatedWhenNumThreadsNonPositive) {
  // To workaround the memory leak in Nvidia's driver.
  absl::LeakCheckDisabler disable_leak_check;

  TrackingExecutorState sentinel_state;
  LiteRtEnvironment env = nullptr;
  ASSERT_EQ(LiteRtCreateEnvironment(0, nullptr, &env), kLiteRtStatusOk);
  absl::Cleanup env_cleanup = [&]() {
    if (env != nullptr) {
      LiteRtDestroyEnvironment(env);
    }
  };

  TfLiteDelegatePtr delegate_zero = CreateMlDriftWebGpuDelegate(
      MakeOptions(/*num_threads_to_compile=*/0), env);
  ASSERT_NE(delegate_zero, nullptr);

  // Install a sentinel executor directly on the shared pipeline cache to
  // detect whether subsequent delegates overwrite it.
  ::ml_drift::webgpu::ComputePipelineCache* cache =
      GetComputePipelineCache(delegate_zero);
  ASSERT_NE(cache, nullptr);
  cache->set_executor(std::make_unique<TrackingExecutor>(&sentinel_state));

  TfLiteDelegatePtr delegate_negative = CreateMlDriftWebGpuDelegate(
      MakeOptions(/*num_threads_to_compile=*/-1), env);
  ASSERT_NE(delegate_negative, nullptr);
  EXPECT_EQ(sentinel_state.destroyed_count.load(std::memory_order_relaxed), 0);

  TfLiteDelegatePtr delegate_zero_again = CreateMlDriftWebGpuDelegate(
      MakeOptions(/*num_threads_to_compile=*/0), env);
  ASSERT_NE(delegate_zero_again, nullptr);
  EXPECT_EQ(sentinel_state.destroyed_count.load(std::memory_order_relaxed), 0);

  // Non-positive requests must not prevent a subsequent positive request from
  // initializing the shared compile executor.
  TfLiteDelegatePtr delegate_positive = CreateMlDriftWebGpuDelegate(
      MakeOptions(/*num_threads_to_compile=*/2), env);
  ASSERT_NE(delegate_positive, nullptr);
  EXPECT_EQ(sentinel_state.destroyed_count.load(std::memory_order_relaxed), 1);

  const std::array<float, 4> expected = {11.0f, 22.0f, 33.0f, 44.0f};
  ASSERT_THAT(RunAddModelWithDelegate(env, std::move(delegate_positive)),
              IsOkAndHolds(Pointwise(FloatNear(1e-5f), expected)));
}

TEST(DelegateWebGpuTest, CompileExecutorInitializedOnceAndReused) {
  // To workaround the memory leak in Nvidia's driver.
  absl::LeakCheckDisabler disable_leak_check;

  TrackingExecutorState sentinel_state;
  LiteRtEnvironment env = nullptr;
  ASSERT_EQ(LiteRtCreateEnvironment(0, nullptr, &env), kLiteRtStatusOk);
  absl::Cleanup env_cleanup = [&]() {
    if (env != nullptr) {
      LiteRtDestroyEnvironment(env);
    }
  };

  TfLiteDelegatePtr delegate_first = CreateMlDriftWebGpuDelegate(
      MakeOptions(/*num_threads_to_compile=*/2), env);
  ASSERT_NE(delegate_first, nullptr);

  // Replace the already-initialized executor with a sentinel before creating
  // another delegate; EnsureCompileExecutor must not overwrite it.
  ::ml_drift::webgpu::ComputePipelineCache* cache =
      GetComputePipelineCache(delegate_first);
  ASSERT_NE(cache, nullptr);
  cache->set_executor(std::make_unique<TrackingExecutor>(&sentinel_state));
  EXPECT_EQ(sentinel_state.destroyed_count.load(std::memory_order_relaxed), 0);

  TfLiteDelegatePtr delegate_second = CreateMlDriftWebGpuDelegate(
      MakeOptions(/*num_threads_to_compile=*/4), env);
  ASSERT_NE(delegate_second, nullptr);
  EXPECT_EQ(sentinel_state.destroyed_count.load(std::memory_order_relaxed), 0);

  const std::array<float, 4> expected = {11.0f, 22.0f, 33.0f, 44.0f};
  ASSERT_THAT(RunAddModelWithDelegate(env, std::move(delegate_second)),
              IsOkAndHolds(Pointwise(FloatNear(1e-5f), expected)));
  EXPECT_GT(sentinel_state.scheduled_count.load(std::memory_order_relaxed), 0);
  EXPECT_EQ(sentinel_state.destroyed_count.load(std::memory_order_relaxed), 0);

  delegate_first.reset();
  LiteRtDestroyEnvironment(env);
  env = nullptr;
  EXPECT_EQ(sentinel_state.destroyed_count.load(std::memory_order_relaxed), 1);
}

TEST(DelegateWebGpuTest, SeparateEnvironmentsUseIndependentCompileExecutors) {
  // To workaround the memory leak in Nvidia's driver.
  absl::LeakCheckDisabler disable_leak_check;

  TrackingExecutorState state_first;
  LiteRtEnvironment env_first = nullptr;
  ASSERT_EQ(LiteRtCreateEnvironment(0, nullptr, &env_first), kLiteRtStatusOk);
  absl::Cleanup env_first_cleanup = [&]() {
    if (env_first != nullptr) {
      LiteRtDestroyEnvironment(env_first);
    }
  };

  TrackingExecutorState state_second;
  LiteRtEnvironment env_second = nullptr;
  ASSERT_EQ(LiteRtCreateEnvironment(0, nullptr, &env_second), kLiteRtStatusOk);
  absl::Cleanup env_second_cleanup = [&]() {
    if (env_second != nullptr) {
      LiteRtDestroyEnvironment(env_second);
    }
  };

  TfLiteDelegatePtr delegate_first = CreateMlDriftWebGpuDelegate(
      MakeOptions(/*num_threads_to_compile=*/2), env_first);
  ASSERT_NE(delegate_first, nullptr);
  ::ml_drift::webgpu::ComputePipelineCache* cache_first =
      GetComputePipelineCache(delegate_first);
  ASSERT_NE(cache_first, nullptr);
  cache_first->set_executor(std::make_unique<TrackingExecutor>(&state_first));

  TfLiteDelegatePtr delegate_second_zero = CreateMlDriftWebGpuDelegate(
      MakeOptions(/*num_threads_to_compile=*/0), env_second);
  ASSERT_NE(delegate_second_zero, nullptr);
  ::ml_drift::webgpu::ComputePipelineCache* cache_second =
      GetComputePipelineCache(delegate_second_zero);
  ASSERT_NE(cache_second, nullptr);
  cache_second->set_executor(std::make_unique<TrackingExecutor>(&state_second));

  TfLiteDelegatePtr delegate_first_extra = CreateMlDriftWebGpuDelegate(
      MakeOptions(/*num_threads_to_compile=*/4), env_first);
  ASSERT_NE(delegate_first_extra, nullptr);
  EXPECT_EQ(state_first.destroyed_count.load(std::memory_order_relaxed), 0);
  EXPECT_EQ(state_second.destroyed_count.load(std::memory_order_relaxed), 0);

  // Initializing the compile executor on env_second must replace env_second's
  // sentinel without affecting env_first.
  TfLiteDelegatePtr delegate_second_positive = CreateMlDriftWebGpuDelegate(
      MakeOptions(/*num_threads_to_compile=*/3), env_second);
  ASSERT_NE(delegate_second_positive, nullptr);
  EXPECT_EQ(state_first.destroyed_count.load(std::memory_order_relaxed), 0);
  EXPECT_EQ(state_second.destroyed_count.load(std::memory_order_relaxed), 1);

  delegate_first.reset();
  delegate_first_extra.reset();
  LiteRtDestroyEnvironment(env_first);
  env_first = nullptr;
  EXPECT_EQ(state_first.destroyed_count.load(std::memory_order_relaxed), 1);
}

TEST(DelegateWebGpuTest, DefaultCompileExecutorRunsMultipleDelegates) {
  // To workaround the memory leak in Nvidia's driver.
  absl::LeakCheckDisabler disable_leak_check;

  LiteRtEnvironment env = nullptr;
  ASSERT_EQ(LiteRtCreateEnvironment(0, nullptr, &env), kLiteRtStatusOk);
  absl::Cleanup env_cleanup = [&]() {
    if (env != nullptr) {
      LiteRtDestroyEnvironment(env);
    }
  };

  TfLiteDelegatePtr delegate_first = CreateMlDriftWebGpuDelegate(
      MakeOptions(/*num_threads_to_compile=*/2), env);
  ASSERT_NE(delegate_first, nullptr);
  TfLiteDelegatePtr delegate_second = CreateMlDriftWebGpuDelegate(
      MakeOptions(/*num_threads_to_compile=*/2), env);
  ASSERT_NE(delegate_second, nullptr);

  const std::array<float, 4> expected = {11.0f, 22.0f, 33.0f, 44.0f};
  ASSERT_THAT(RunAddModelWithDelegate(env, std::move(delegate_first)),
              IsOkAndHolds(Pointwise(FloatNear(1e-5f), expected)));
  ASSERT_THAT(RunAddModelWithDelegate(env, std::move(delegate_second)),
              IsOkAndHolds(Pointwise(FloatNear(1e-5f), expected)));
}

#endif  // !defined(__EMSCRIPTEN__)

}  // namespace
}  // namespace litert::ml_drift
