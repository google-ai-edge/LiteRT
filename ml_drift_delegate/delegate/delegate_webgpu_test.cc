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

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/debugging/leak_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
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
#include "ml_drift_delegate/delegate/precision.h"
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
#include "tflite/schema/schema_generated.h"
#include "tflite/version.h"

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

struct MultiSubgraphSpec {
  std::string name;
  int tokens;
  bool include_extra_head;
};

// Builds a multi-subgraph TFLite FlatBuffer model where all subgraphs share
// quantized FC weights (INT8 per-channel, INT4 per-channel, INT8 per-tensor)
// and optional subgraphs include an extra INT4 head weight.
std::vector<uint8_t> BuildMultiSubgraphQuantizedFcModel(
    const std::vector<MultiSubgraphSpec>& subgraphs_spec, int channels) {
  flatbuffers::FlatBufferBuilder builder;

  auto opcodes_vec = builder.CreateVector(
      std::vector<flatbuffers::Offset<tflite::OperatorCode>>{
          tflite::CreateOperatorCode(
              builder,
              /*deprecated_builtin_code=*/
              tflite::BuiltinOperator_FULLY_CONNECTED,
              /*custom_code=*/0, /*version=*/12,
              /*builtin_code=*/tflite::BuiltinOperator_FULLY_CONNECTED)});

  auto make_int8_weights = [&](int seed) {
    std::vector<uint8_t> bytes(channels * channels);
    for (int i = 0; i < channels * channels; ++i) {
      int8_t v = static_cast<int8_t>(((i * 37 + seed * 17 + 11) % 251) - 125);
      bytes[i] = static_cast<uint8_t>(v);
    }
    return bytes;
  };
  auto make_int4_weights = [&](int seed) {
    // Packed 2 int4 values per byte: low nibble = even, high nibble = odd.
    std::vector<uint8_t> bytes((channels * channels) / 2);
    for (int i = 0; i < channels * channels; i += 2) {
      int8_t v0 = static_cast<int8_t>(((i * 13 + seed * 7 + 3) % 15) - 7);
      int8_t v1 = static_cast<int8_t>((((i + 1) * 13 + seed * 7 + 3) % 15) - 7);
      bytes[i / 2] = static_cast<uint8_t>((v0 & 0x0F) | ((v1 & 0x0F) << 4));
    }
    return bytes;
  };

  // Buffers:
  // 0: empty
  // 1: W0 (INT8 per-channel)
  // 2: W1 (INT4 per-channel)
  // 3: W2 (INT8 per-tensor)
  // 4: W3 (INT4 per-channel, extra head)
  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers;
  buffers.push_back(tflite::CreateBuffer(builder));
  buffers.push_back(tflite::CreateBuffer(
      builder, builder.CreateVector(make_int8_weights(1))));
  buffers.push_back(tflite::CreateBuffer(
      builder, builder.CreateVector(make_int4_weights(2))));
  buffers.push_back(tflite::CreateBuffer(
      builder, builder.CreateVector(make_int8_weights(3))));
  buffers.push_back(tflite::CreateBuffer(
      builder, builder.CreateVector(make_int4_weights(4))));

  auto make_quant = [&](bool per_channel, float base_scale) {
    std::vector<float> scales(per_channel ? channels : 1);
    for (size_t i = 0; i < scales.size(); ++i) {
      scales[i] = base_scale * (1.0f + 0.05f * static_cast<float>(i % 7));
    }
    return tflite::CreateQuantizationParameters(
        builder, /*min=*/0, /*max=*/0, builder.CreateVector(scales),
        builder.CreateVector(std::vector<int64_t>(scales.size(), 0)),
        tflite::QuantizationDetails_NONE, /*details=*/0,
        /*quantized_dimension=*/0);
  };

  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs;
  for (const auto& spec : subgraphs_spec) {
    std::vector<flatbuffers::Offset<tflite::Tensor>> tensors;
    std::vector<flatbuffers::Offset<tflite::Operator>> ops;

    // Tensor 0: input [1, tokens, channels]
    tensors.push_back(tflite::CreateTensor(
        builder,
        builder.CreateVector(std::vector<int32_t>{1, spec.tokens, channels}),
        tflite::TensorType_FLOAT32, /*buffer=*/0,
        builder.CreateString("input")));

    int cur_act = 0;
    auto add_qfc = [&](int buffer_idx, tflite::TensorType qtype,
                       bool per_channel, float base_scale,
                       const std::string& tag) {
      int w_q = static_cast<int>(tensors.size());
      tensors.push_back(tflite::CreateTensor(
          builder,
          builder.CreateVector(std::vector<int32_t>{channels, channels}), qtype,
          buffer_idx, builder.CreateString(absl::StrCat(tag, "_q")),
          make_quant(per_channel, base_scale)));
      int out = static_cast<int>(tensors.size());
      tensors.push_back(tflite::CreateTensor(
          builder,
          builder.CreateVector(std::vector<int32_t>{1, spec.tokens, channels}),
          tflite::TensorType_FLOAT32, /*buffer=*/0,
          builder.CreateString(absl::StrCat(tag, "_out"))));

      ops.push_back(tflite::CreateOperator(
          builder, /*opcode_index=*/0,
          builder.CreateVector(std::vector<int32_t>{cur_act, w_q, -1}),
          builder.CreateVector(std::vector<int32_t>{out}),
          tflite::BuiltinOptions_FullyConnectedOptions,
          tflite::CreateFullyConnectedOptions(
              builder, tflite::ActivationFunctionType_NONE,
              tflite::FullyConnectedOptionsWeightsFormat_DEFAULT,
              /*keep_num_dims=*/true)
              .Union()));
      cur_act = out;
    };

    add_qfc(/*buffer_idx=*/1, tflite::TensorType_INT8, /*per_channel=*/true,
            0.002f, "fc0");
    add_qfc(/*buffer_idx=*/2, tflite::TensorType_INT4, /*per_channel=*/true,
            0.02f, "fc1");
    add_qfc(/*buffer_idx=*/3, tflite::TensorType_INT8, /*per_channel=*/true,
            0.002f, "fc2");
    if (spec.include_extra_head) {
      add_qfc(/*buffer_idx=*/4, tflite::TensorType_INT4, /*per_channel=*/true,
              0.02f, "head");
    }

    subgraphs.push_back(tflite::CreateSubGraph(
        builder, builder.CreateVector(tensors),
        builder.CreateVector(std::vector<int32_t>{0}),
        builder.CreateVector(std::vector<int32_t>{cur_act}),
        builder.CreateVector(ops), builder.CreateString(spec.name)));
  }

  auto model =
      tflite::CreateModel(builder, TFLITE_SCHEMA_VERSION, opcodes_vec,
                          builder.CreateVector(subgraphs),
                          builder.CreateString("MultiSubgraphQuantizedFcModel"),
                          builder.CreateVector(buffers));
  builder.Finish(model, tflite::ModelIdentifier());
  return std::vector<uint8_t>(builder.GetBufferPointer(),
                              builder.GetBufferPointer() + builder.GetSize());
}

absl::StatusOr<std::vector<std::vector<float>>> RunMultiSubgraphModel(
    const std::vector<uint8_t>& model_buf,
    const std::vector<MultiSubgraphSpec>& specs, int channels,
    LiteRtEnvironment env, TfLiteDelegatePtr delegate) {
  auto model = tflite::FlatBufferModel::BuildFromBuffer(
      reinterpret_cast<const char*>(model_buf.data()), model_buf.size());
  if (!model) {
    return absl::InternalError("Failed to build FlatBufferModel.");
  }
  std::unique_ptr<tflite::Interpreter> interpreter;
  if (tflite::InterpreterBuilder(
          *model, tflite::ops::builtin::BuiltinOpResolver())(&interpreter) !=
          kTfLiteOk ||
      !interpreter) {
    return absl::InternalError("Failed to build Interpreter.");
  }

  std::unique_ptr<LiteRtExternalLiteRtBufferContextT> buffer_context;
  if (delegate != nullptr) {
    auto get_tensor_id = [&interpreter](const TfLiteOpaqueTensor* target_tensor)
        -> litert::internal::TfLiteTensorIdentifier {
      litert::Expected<litert::internal::TfLiteTensorIdentifier> tensor_id =
          litert::internal::GetTensorIdentifier(
              *interpreter,
              reinterpret_cast<const TfLiteTensor*>(target_tensor));
      if (!tensor_id) {
        return {-1, -1};
      }
      return *tensor_id;
    };
    buffer_context = std::make_unique<LiteRtExternalLiteRtBufferContextT>(
        env, get_tensor_id);
    interpreter->SetExternalContext(kTfLiteLiteRtBufferContext,
                                    buffer_context.get());
    if (interpreter->ModifyGraphWithDelegate(std::move(delegate)) !=
        kTfLiteOk) {
      return absl::InternalError("ModifyGraphWithDelegate failed.");
    }
  }

  std::vector<std::vector<float>> outputs;
  for (size_t s = 0; s < specs.size(); ++s) {
    tflite::Subgraph* sg = interpreter->subgraph(s);
    if (sg->AllocateTensors() != kTfLiteOk) {
      return absl::InternalError(
          absl::StrCat("AllocateTensors failed for subgraph ", s));
    }
    const size_t n = static_cast<size_t>(specs[s].tokens) * channels;
    float* in = sg->tensor(sg->inputs()[0])->data.f;
    for (size_t i = 0; i < n; ++i) {
      in[i] = 0.05f *
              static_cast<float>(static_cast<int>((i * 19 + s * 5) % 29) - 14);
    }
    if (sg->Invoke() != kTfLiteOk) {
      return absl::InternalError(
          absl::StrCat("Invoke failed for subgraph ", s));
    }
    const float* out = sg->tensor(sg->outputs()[0])->data.f;
    outputs.emplace_back(out, out + n);
  }
  return outputs;
}

absl::Status ReinitWebGpuEnvArchitecture(TfLiteDelegate* delegate,
                                         absl::string_view arch) {
  auto* delegate_data = reinterpret_cast<MlDriftDelegateData*>(delegate->data_);
  auto* backend =
      dynamic_cast<GpuBackendWebGpu*>(delegate_data->shared_backend.get());
  if (backend == nullptr) {
    return absl::InternalError("Expected GpuBackendWebGpu.");
  }
  auto& wgpu_env = backend->wgpu_env();
  wgpu::AdapterInfo adapter_info;
  wgpu_env.device().GetAdapterInfo(&adapter_info);
  auto* c_info = reinterpret_cast<WGPUAdapterInfo*>(&adapter_info);
  const WGPUStringView orig_arch = c_info->architecture;
  c_info->architecture = {arch.data(), arch.size()};
  absl::Cleanup restore_arch = [&]() { c_info->architecture = orig_arch; };
  if (wgpu_env.device().HasFeature(wgpu::FeatureName::ShaderF16)) {
    wgpu_env.RequestExtension("shader_f16");
  }
  if (wgpu_env.device().HasFeature(wgpu::FeatureName::Subgroups)) {
    wgpu_env.RequestExtension("subgroups");
  }
  return wgpu_env.Initialize(wgpu_env.device(), adapter_info);
}

TEST(DelegateWebGpuTest,
     MultiSubgraphQuantizedFcWithFdWeightCacheMatchesCpuColdAndWarm) {
  // To workaround the memory leak in Nvidia's driver.
  absl::LeakCheckDisabler disable_leak_check;

  constexpr int kChannels = 64;
  const std::vector<std::vector<MultiSubgraphSpec>> orderings = {
      // Prefill first, identical-topology prefill second, decode+head third.
      {{"prefill_32", 32, false},
       {"prefill_64", 64, false},
       {"decode", 1, true}},
      // Decode first, prefill second, identical-topology prefill third.
      {{"decode", 1, true},
       {"prefill_32", 32, false},
       {"prefill_64", 64, false}},
      // Decode without extra head (identical topology to prefill_32!).
      {{"decode_same_topo", 1, false}, {"prefill_32_same_topo", 32, false}},
      {{"prefill_32_same_topo", 32, false}, {"decode_same_topo", 1, false}},
  };

  for (size_t order_idx = 0; order_idx < orderings.size(); ++order_idx) {
    const auto& specs = orderings[order_idx];
    SCOPED_TRACE(absl::StrCat("ordering=", order_idx));
    const std::vector<uint8_t> model_buf =
        BuildMultiSubgraphQuantizedFcModel(specs, kChannels);

    ASSERT_OK_AND_ASSIGN(
        const auto cpu_outputs,
        RunMultiSubgraphModel(
            model_buf, specs, kChannels, /*env=*/nullptr,
            TfLiteDelegatePtr(nullptr, [](TfLiteDelegate*) {})));

    std::string weight_cache_path = absl::StrCat(
        ::testing::TempDir(), "/dp4a_weight_cache_", order_idx, ".bin");
    std::string prog_cache_path = absl::StrCat(
        ::testing::TempDir(), "/dp4a_prog_cache_", order_idx, ".bin");
    int weight_fd =
        open(weight_cache_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
    ASSERT_GE(weight_fd, 0);
    int prog_fd =
        open(prog_cache_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
    ASSERT_GE(prog_fd, 0);
    absl::Cleanup fd_cleanup = [&]() {
      close(weight_fd);
      close(prog_fd);
    };

    for (int run = 0; run < 3; ++run) {
      // run 0: cold build (weight + program cache)
      // run 1: warm reload (both caches hit)
      // run 2: warm weight cache, cold program cache
      SCOPED_TRACE(absl::StrCat("run=", run));
      if (run == 2) {
        ASSERT_EQ(ftruncate(prog_fd, 0), 0);
        ASSERT_EQ(lseek(prog_fd, 0, SEEK_SET), 0);
      }

      LiteRtEnvironment env = nullptr;
      ASSERT_EQ(LiteRtCreateEnvironment(0, nullptr, &env), kLiteRtStatusOk);
      absl::Cleanup env_cleanup = [&]() {
        if (env != nullptr) {
          LiteRtDestroyEnvironment(env);
        }
      };

      MlDriftDelegateOptionsPtr options =
          MlDriftWebGpuDelegateDefaultOptionsPtr();
      options->runtime_context = LrtGetRuntimeContext();
      options->precision = kFp16;
      options->enable_constant_tensors_sharing = true;
      options->convert_weights_on_gpu = true;
      options->allow_src_quantized_fc_conv_ops = true;
      options->serialize_external_tensors = true;
      options->serialize_program_cache = true;
      options->weight_cache_fd = dup(weight_fd);
      options->program_cache_fd = dup(prog_fd);
      options->model_token = "dp4a_multi_subgraph_test";
      ASSERT_GE(options->weight_cache_fd, 0);
      ASSERT_GE(options->program_cache_fd, 0);

      TfLiteDelegatePtr delegate =
          CreateMlDriftWebGpuDelegate(std::move(options), env);
      ASSERT_NE(delegate, nullptr);

      // Dawn on Forge H100 reports an empty `architecture` string, so
      // `NvidiaInfo` leaves `architecture == kUnknown` and skips DP4A kernels.
      // Re-initialize the WebGPU environment with `architecture = "hopper"` so
      // this test exercises real H100 DP4A `conv_generic_int8` +
      // `weights_sum_i` execution.
      {
        auto* delegate_data =
            reinterpret_cast<MlDriftDelegateData*>(delegate->data_);
        auto* backend = dynamic_cast<GpuBackendWebGpu*>(
            delegate_data->shared_backend.get());
        ASSERT_NE(backend, nullptr);
        if (!backend->wgpu_env().GetInfo().SupportsAcceleratedDp4a() &&
            backend->wgpu_env().GetInfo().IsNvidia()) {
          ASSERT_OK(ReinitWebGpuEnvArchitecture(delegate.get(), "hopper"));
        }
        if (backend->wgpu_env().GetInfo().IsNvidia()) {
          ASSERT_TRUE(backend->wgpu_env().GetInfo().SupportsAcceleratedDp4a());
        }
      }

      ASSERT_OK_AND_ASSIGN(const auto gpu_outputs,
                           RunMultiSubgraphModel(model_buf, specs, kChannels,
                                                 env, std::move(delegate)));

      ASSERT_EQ(gpu_outputs.size(), cpu_outputs.size());
      for (size_t s = 0; s < specs.size(); ++s) {
        SCOPED_TRACE(absl::StrCat("subgraph=", specs[s].name));
        ASSERT_EQ(gpu_outputs[s].size(), cpu_outputs[s].size());
        float max_abs_diff = 0.0f;
        for (size_t i = 0; i < cpu_outputs[s].size(); ++i) {
          max_abs_diff = std::max(
              max_abs_diff, std::abs(gpu_outputs[s][i] - cpu_outputs[s][i]));
        }
        EXPECT_LT(max_abs_diff, 0.1f)
            << "Max abs diff too large on ordering=" << order_idx
            << " run=" << run << " subgraph=" << specs[s].name;
      }
    }
  }
}

TEST(DelegateWebGpuTest,
     StaleProgramCacheWithDifferentExternalImmutableTensorsIsNotReused) {
  // To workaround the memory leak in Nvidia's driver.
  absl::LeakCheckDisabler disable_leak_check;

  constexpr int kChannels = 64;
  const std::vector<MultiSubgraphSpec> specs = {
      {"decode", 1, true},
      {"prefill_32", 32, false},
      {"prefill_64", 64, false},
  };
  const std::vector<uint8_t> model_buf =
      BuildMultiSubgraphQuantizedFcModel(specs, kChannels);

  ASSERT_OK_AND_ASSIGN(const auto cpu_outputs,
                       RunMultiSubgraphModel(
                           model_buf, specs, kChannels, /*env=*/nullptr,
                           TfLiteDelegatePtr(nullptr, [](TfLiteDelegate*) {})));

  const std::string weight_cache_path =
      absl::StrCat(::testing::TempDir(), "/stale_ext_imm_weight_cache.bin");
  const std::string prog_cache_path =
      absl::StrCat(::testing::TempDir(), "/stale_ext_imm_prog_cache.bin");
  int weight_fd =
      open(weight_cache_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
  ASSERT_GE(weight_fd, 0);
  int prog_fd = open(prog_cache_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
  ASSERT_GE(prog_fd, 0);
  absl::Cleanup fd_cleanup = [&]() {
    close(weight_fd);
    close(prog_fd);
  };

  auto get_file_size = [](int fd) -> off_t {
    struct stat st = {};
    EXPECT_EQ(fstat(fd, &st), 0);
    return st.st_size;
  };

  auto run_pass = [&](bool enable_dp4a, const char* label) {
    SCOPED_TRACE(label);
    LiteRtEnvironment env = nullptr;
    ASSERT_EQ(LiteRtCreateEnvironment(0, nullptr, &env), kLiteRtStatusOk);
    absl::Cleanup env_cleanup = [&]() {
      if (env != nullptr) {
        LiteRtDestroyEnvironment(env);
      }
    };

    MlDriftDelegateOptionsPtr options =
        MlDriftWebGpuDelegateDefaultOptionsPtr();
    options->runtime_context = LrtGetRuntimeContext();
    options->precision = kFp16;
    options->enable_constant_tensors_sharing = true;
    options->convert_weights_on_gpu = true;
    options->allow_src_quantized_fc_conv_ops = true;
    options->serialize_external_tensors = true;
    options->serialize_program_cache = true;
    options->weight_cache_fd = dup(weight_fd);
    options->program_cache_fd = dup(prog_fd);
    options->model_token = "stale_ext_imm_test";
    ASSERT_GE(options->weight_cache_fd, 0);
    ASSERT_GE(options->program_cache_fd, 0);

    TfLiteDelegatePtr delegate =
        CreateMlDriftWebGpuDelegate(std::move(options), env);
    ASSERT_NE(delegate, nullptr);

    auto* delegate_data =
        reinterpret_cast<MlDriftDelegateData*>(delegate->data_);
    auto* backend =
        dynamic_cast<GpuBackendWebGpu*>(delegate_data->shared_backend.get());
    ASSERT_NE(backend, nullptr);
    if (!backend->wgpu_env().GetInfo().IsNvidia()) {
      GTEST_SKIP() << "DP4A architecture toggle requires an NVIDIA adapter.";
    }
    ASSERT_OK(ReinitWebGpuEnvArchitecture(delegate.get(),
                                          enable_dp4a ? "hopper" : ""));
    ASSERT_EQ(backend->wgpu_env().GetInfo().SupportsAcceleratedDp4a(),
              enable_dp4a);

    ASSERT_OK_AND_ASSIGN(const auto gpu_outputs,
                         RunMultiSubgraphModel(model_buf, specs, kChannels, env,
                                               std::move(delegate)));

    ASSERT_EQ(gpu_outputs.size(), cpu_outputs.size());
    for (size_t s = 0; s < specs.size(); ++s) {
      SCOPED_TRACE(absl::StrCat("subgraph=", specs[s].name));
      ASSERT_EQ(gpu_outputs[s].size(), cpu_outputs[s].size());
      float max_abs_diff = 0.0f;
      for (size_t i = 0; i < cpu_outputs[s].size(); ++i) {
        max_abs_diff = std::max(
            max_abs_diff, std::abs(gpu_outputs[s][i] - cpu_outputs[s][i]));
      }
      EXPECT_LT(max_abs_diff, 0.1f) << "Max abs diff too large on " << label
                                    << " subgraph=" << specs[s].name;
    }
  };

  // Run 0: Populate weight + program cache without `weights_sum_i` (non-DP4A).
  run_pass(/*enable_dp4a=*/false, "non_dp4a_cold");
  if (::testing::Test::IsSkipped()) {
    return;
  }
  const off_t size_after_run0 = get_file_size(prog_fd);
  EXPECT_GT(size_after_run0, 0);

  // Run 1: Load the same cache files with identical delegate options under DP4A
  // (which attaches `weights_sum_i` and shifts `external_immutable_tensors`
  // ValueIds). The program cache must miss and rebuild rather than misbinding
  // the stale entry, while still reusing the read-only weight cache.
  run_pass(/*enable_dp4a=*/true, "dp4a_on_stale_cache");
  const off_t size_after_run1 = get_file_size(prog_fd);
  EXPECT_GT(size_after_run1, size_after_run0);

  // Run 2: Reload under DP4A with unchanged `external_immutable_tensors` — must
  // hit all rebuilt program cache entries without appending new blobs.
  run_pass(/*enable_dp4a=*/true, "dp4a_warm");
  const off_t size_after_run2 = get_file_size(prog_fd);
  EXPECT_EQ(size_after_run2, size_after_run1);
}

#endif  // !defined(__EMSCRIPTEN__)

}  // namespace
}  // namespace litert::ml_drift
