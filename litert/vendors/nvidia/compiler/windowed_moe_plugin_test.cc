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

#include "litert/vendors/nvidia/compiler/windowed_moe_plugin.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>  // NOLINT(build/c++11)
#include <numeric>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <unordered_map>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/cc/litert_expected.h"
#include "litert/vendors/nvidia/cache_layout.h"
#include "litert/vendors/nvidia/compiler/tensorrt_rtx_plugin_compat.h"
#include "litert/vendors/nvidia/dispatch/moe_stream_session.h"
#include "NvInfer.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/moe_stream_mailbox.h"
#include "weight_loader/streaming/expert_record_layout.h"
#include "weight_loader/streaming/expert_record_source.h"
#include "weight_loader/streaming/io_executor.h"
#include "weight_loader/streaming/testing/fake_expert_record_source.h"
#include "weight_loader/streaming/testing/synthetic_expert_bank.h"
#include "weight_loader/streaming/windowed_moe_reference.h"
#include "weight_loader/streaming/windowed_op_schema.h"
#include "weight_loader/streaming/windowed_router.h"

namespace litert::nvidia {
namespace {

using ::weight_loader::streaming::ExpertRecordLayout;
using ::weight_loader::streaming::ExpertRecordSource;
using ::weight_loader::streaming::IoExecutor;
using ::weight_loader::streaming::WindowedMoeParams;
using ::weight_loader::streaming::WindowedMoeReference;
using ::weight_loader::streaming::WindowedRouterParams;
using ::weight_loader::streaming::WindowedRouterSelect;
using ::weight_loader::streaming::stream_testing::FakeExpertRecordSource;
using ::weight_loader::streaming::stream_testing::SyntheticRandom;

bool HasCudaDevice() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

template <typename T>
T Must(Expected<T> value) {
  EXPECT_TRUE(value.HasValue()) << value.Error().Message();
  return std::move(value.Value());
}

class QuietLogger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* msg) noexcept override {
    if (severity <= Severity::kERROR) {
      std::fprintf(stderr, "[WindowedMoePluginTest][ERR] %s\n", msg);
    }
  }
};

template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(size_t count) { Reset(count); }
  ~DeviceBuffer() {
    if (ptr_ != nullptr) cudaFree(ptr_);
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  void Reset(size_t count) {
    if (ptr_ != nullptr) {
      cudaFree(ptr_);
      ptr_ = nullptr;
    }
    count_ = count;
    if (count_ > 0) {
      ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&ptr_), count_ * sizeof(T)),
                cudaSuccess);
    }
  }

  void CopyFromHost(const T* src, size_t count, cudaStream_t stream) {
    ASSERT_LE(count, count_);
    ASSERT_EQ(cudaMemcpyAsync(ptr_, src, count * sizeof(T),
                              cudaMemcpyHostToDevice, stream),
              cudaSuccess);
  }

  void CopyToHost(T* dst, size_t count, cudaStream_t stream) const {
    ASSERT_LE(count, count_);
    ASSERT_EQ(cudaMemcpyAsync(dst, ptr_, count * sizeof(T),
                              cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
  }

  T* data() const { return ptr_; }

 private:
  T* ptr_ = nullptr;
  size_t count_ = 0;
};

struct StreamGuard {
  cudaStream_t stream = nullptr;
  StreamGuard() {
    EXPECT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
              cudaSuccess);
  }
  ~StreamGuard() {
    if (stream != nullptr) cudaStreamDestroy(stream);
  }
};

// MoeStreamBinder backed by a MoeStreamSession, recording bind calls for tests.
class SessionBinder final : public MoeStreamBinder {
 public:
  explicit SessionBinder(std::shared_ptr<MoeStreamSession> session)
      : session_(std::move(session)) {}

  void RegisterGroupSpec(const GroupSpec& spec) noexcept override {
    if (spec.bank_length == 0 || spec.layout.record_stride == 0) return;
    MoeStreamSession::GroupSpec sspec;
    sspec.external_buffer_id = spec.external_buffer_id;
    sspec.bank_length = spec.bank_length;
    sspec.window = spec.window;
    sspec.layout = spec.layout;
    if (spec.initial_ids != nullptr && spec.window > 0) {
      sspec.initial_ids.assign(spec.initial_ids,
                               spec.initial_ids + spec.window);
    }
    std::lock_guard<std::mutex> lock(mutex_);
    registered_specs_[spec.external_buffer_id] = std::move(sspec);
  }

  std::shared_ptr<void> Bind(const GroupSpec& spec,
                             LiteRtNvidiaMoeStreamGroup* group,
                             std::string* error) noexcept override {
    if (group == nullptr || session_ == nullptr) {
      if (error != nullptr) *error = "null group or session";
      return nullptr;
    }
    bind_calls_.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(mutex_);
    if (spec.bank_length == 0 && spec.layout.record_stride == 0) {
      auto it = handles_.find(spec.external_buffer_id);
      if (it != handles_.end()) {
        FillGroup(it->second, group);
        return it->second.owner();
      }
      auto spec_it = registered_specs_.find(spec.external_buffer_id);
      if (spec_it == registered_specs_.end()) {
        if (error != nullptr) *error = "group spec not registered";
        return nullptr;
      }
      auto handle_or = session_->AttachGroup(spec_it->second);
      if (!handle_or.HasValue()) {
        if (error != nullptr) *error = handle_or.Error().Message();
        return nullptr;
      }
      handles_[spec.external_buffer_id] = handle_or.Value();
      FillGroup(handle_or.Value(), group);
      return handle_or.Value().owner();
    }
    MoeStreamSession::GroupSpec sspec;
    sspec.external_buffer_id = spec.external_buffer_id;
    sspec.bank_length = spec.bank_length;
    sspec.window = spec.window;
    sspec.layout = spec.layout;
    if (spec.initial_ids != nullptr && spec.window > 0) {
      sspec.initial_ids.assign(spec.initial_ids,
                               spec.initial_ids + spec.window);
    }
    auto handle_or = session_->AttachGroup(sspec);
    if (!handle_or.HasValue()) {
      if (error != nullptr) *error = handle_or.Error().Message();
      return nullptr;
    }
    handles_[spec.external_buffer_id] = handle_or.Value();
    FillGroup(handle_or.Value(), group);
    return handle_or.Value().owner();
  }

  int bind_calls() const { return bind_calls_.load(std::memory_order_relaxed); }

  MoeStreamSession::GroupHandle HandleFor(uint32_t ext_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = handles_.find(ext_id);
    return it != handles_.end() ? it->second : MoeStreamSession::GroupHandle{};
  }

 private:
  static void FillGroup(const MoeStreamSession::GroupHandle& handle,
                        LiteRtNvidiaMoeStreamGroup* out) {
    out->mailbox = handle.device_mailbox();
    out->shadow = handle.device_shadow();
    out->host_ring = handle.device_host_ring();
    out->device_ring = handle.device_ring();
  }

  std::shared_ptr<MoeStreamSession> session_;
  std::atomic<int> bind_calls_{0};
  mutable std::mutex mutex_;
  std::unordered_map<uint32_t, MoeStreamSession::GroupHandle> handles_;
  std::unordered_map<uint32_t, MoeStreamSession::GroupSpec> registered_specs_;
};

std::vector<uint8_t> BuildRouterAndMoeEngine(
    const ExpertRecordLayout& layout, int32_t window, uint32_t ext_buf_id,
    bool router_bound, bool mark_state_in_place, nvinfer1::ILogger& logger) {
  std::unique_ptr<nvinfer1::IBuilder> builder(
      nvinfer1::createInferBuilder(logger));
  EXPECT_NE(builder, nullptr);
  std::unique_ptr<nvinfer1::INetworkDefinition> network(
      builder->createNetworkV2(0));
  EXPECT_NE(network, nullptr);

  auto* logits = network->addInput(
      "logits", nvinfer1::DataType::kFLOAT,
      nvinfer1::Dims3{1, 1, static_cast<int32_t>(layout.num_experts)});
  auto* state_in = network->addInput(
      "window_state_in", nvinfer1::DataType::kINT32,
      nvinfer1::Dims2{1, window + 1});
  auto* z_in = network->addInput(
      "z_in", nvinfer1::DataType::kFLOAT,
      nvinfer1::Dims3{1, 1, static_cast<int32_t>(layout.latent_dim)});
  EXPECT_NE(logits, nullptr);
  EXPECT_NE(state_in, nullptr);
  EXPECT_NE(z_in, nullptr);

  WindowedRouterSelectPluginParams rparams;
  rparams.experts = static_cast<int32_t>(layout.num_experts);
  rparams.window = window;
  rparams.rows = 1;
  rparams.combine = 0;
  rparams.logits_type = 0;
  rparams.bound = router_bound;
  rparams.external_buffer_id = ext_buf_id;
  rparams.lookahead_distance = 0;
  std::unique_ptr<nvinfer1::IPluginV3> rplugin(
      CreateWindowedRouterSelectPlugin(rparams));
  EXPECT_NE(rplugin, nullptr);

  nvinfer1::ITensor* r_inputs[2] = {logits, state_in};
  auto* r_layer =
      tensorrt_rtx_1_5_0_99::AddPluginV3(*network, r_inputs, 2, *rplugin);
  EXPECT_NE(r_layer, nullptr);

  auto* state_out = r_layer->getOutput(0);
  auto* trace = r_layer->getOutput(1);
  auto* weights = r_layer->getOutput(2);
  const std::string state_out_name =
      mark_state_in_place ? InPlaceStateOutputName("window_state_out", 1)
                          : "window_state_out";
  state_out->setName(state_out_name.c_str());
  network->markOutput(*state_out);

  WindowedMoePluginParams mparams;
  mparams.experts = static_cast<int32_t>(layout.num_experts);
  mparams.window = window;
  mparams.rows = 1;
  mparams.latent = static_cast<int32_t>(layout.latent_dim);
  mparams.ffw = static_cast<int32_t>(layout.ffw_dim);
  mparams.weight_bits = static_cast<int32_t>(layout.weight_bits);
  mparams.zero_point_offset = layout.weight_zero_point_offset;
  mparams.record_stride = static_cast<int32_t>(layout.record_stride);
  mparams.record_alignment = static_cast<int32_t>(layout.record_alignment);
  mparams.gate_offset = static_cast<int32_t>(layout.gate_packed_offset);
  mparams.down_offset = static_cast<int32_t>(layout.down_packed_offset);
  mparams.gate_scale_offset = static_cast<int32_t>(layout.gate_scale_offset);
  mparams.down_scale_offset = static_cast<int32_t>(layout.down_scale_offset);
  mparams.activation_type = 0;
  mparams.external_buffer_id = ext_buf_id;
  mparams.bank_length = layout.bank_bytes();
  mparams.router_bound = router_bound;
  std::unique_ptr<nvinfer1::IPluginV3> mplugin(
      CreateWindowedMoePlugin(mparams));
  EXPECT_NE(mplugin, nullptr);

  nvinfer1::ITensor* m_inputs[3] = {z_in, trace, weights};
  auto* m_layer =
      tensorrt_rtx_1_5_0_99::AddPluginV3(*network, m_inputs, 3, *mplugin);
  EXPECT_NE(m_layer, nullptr);
  auto* z_out = m_layer->getOutput(0);
  z_out->setName("z_out");
  network->markOutput(*z_out);

  std::unique_ptr<nvinfer1::IBuilderConfig> config(
      builder->createBuilderConfig());
  EXPECT_NE(config, nullptr);
  std::unique_ptr<nvinfer1::IHostMemory> plan(
      builder->buildSerializedNetwork(*network, *config));
  EXPECT_NE(plan, nullptr);
  if (plan == nullptr) return {};
  const auto* bytes = static_cast<const uint8_t*>(plan->data());
  return std::vector<uint8_t>(bytes, bytes + plan->size());
}

// ---------------------------------------------------------------------------
// Required N4 GPU test cases (§12.2)
// ---------------------------------------------------------------------------

TEST(WindowedMoePluginTest, RuntimeLocalCreatorTakesPrecedence) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  EnsureWindowedMoePluginsRegistered();
  QuietLogger logger;
  const ExpertRecordLayout layout = ExpertRecordLayout::Canonical(
      /*num_experts=*/16, /*ffw_dim=*/64, /*latent_dim=*/64,
      /*weight_bits=*/2, /*zero_point_offset=*/1.5f);
  constexpr int32_t kWindow = 4;
  constexpr uint32_t kExtId = 11;

  const std::vector<uint8_t> plan = BuildRouterAndMoeEngine(
      layout, kWindow, kExtId, /*router_bound=*/true,
      /*mark_state_in_place=*/false, logger);
  ASSERT_FALSE(plan.empty());

  MoeStreamSessionConfig cfg;
  cfg.enable_calibration = false;
  cfg.io_threads = 2;
  FakeExpertRecordSource* raw_source = nullptr;
  auto session = Must(MoeStreamSession::Create(
      cfg,
      [&raw_source](uint32_t /*id*/, const ExpertRecordLayout& l,
                    uint64_t /*bank_len*/, IoExecutor* exec)
          -> Expected<std::unique_ptr<ExpertRecordSource>> {
        auto src =
            std::make_unique<FakeExpertRecordSource>(l, /*seed=*/0xabcULL, exec);
        raw_source = src.get();
        return std::unique_ptr<ExpertRecordSource>(std::move(src));
      },
      CreateCudaMoeStreamDeviceBackend()));

  SessionBinder binder(session);
  auto router_creator = NewWindowedRouterSelectCreator(&binder);
  auto moe_creator = NewWindowedMoeCreator(&binder);

  // Register runtime-local bound creators on IRuntime::getPluginRegistry()
  // although the global unbound creators already exist.
  {
    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    ASSERT_NE(runtime, nullptr);
    ASSERT_TRUE(
        runtime->getPluginRegistry().registerCreator(*router_creator, ""));
    ASSERT_TRUE(runtime->getPluginRegistry().registerCreator(*moe_creator, ""));

    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(plan.data(), plan.size()));
    ASSERT_NE(engine, nullptr);
    std::unique_ptr<nvinfer1::IExecutionContext> context(
        engine->createExecutionContext());
    ASSERT_NE(context, nullptr);

    // Both WindowedMoe (at deserialize) and RouterSelect (at attachToContext)
    // must have bound through the runtime-local creators.
    EXPECT_GE(binder.bind_calls(), 2);

    StreamGuard stream;
    DeviceBuffer<float> d_logits(layout.num_experts);
    DeviceBuffer<int32_t> d_state_in(kWindow + 1);
    DeviceBuffer<int32_t> d_state_out(kWindow + 1);
    DeviceBuffer<float> d_z_in(layout.latent_dim);
    DeviceBuffer<float> d_z_out(layout.latent_dim);

    std::vector<float> logits(layout.num_experts, 0.0f);
    logits[5] = 3.0f;
    std::vector<int32_t> state_in(kWindow + 1, 0);
    std::vector<float> z_in(layout.latent_dim, 0.5f);
    d_logits.CopyFromHost(logits.data(), logits.size(), stream.stream);
    d_state_in.CopyFromHost(state_in.data(), state_in.size(), stream.stream);
    d_z_in.CopyFromHost(z_in.data(), z_in.size(), stream.stream);

    ASSERT_TRUE(context->setTensorAddress("logits", d_logits.data()));
    ASSERT_TRUE(context->setTensorAddress("window_state_in", d_state_in.data()));
    ASSERT_TRUE(
        context->setTensorAddress("window_state_out", d_state_out.data()));
    ASSERT_TRUE(context->setTensorAddress("z_in", d_z_in.data()));
    ASSERT_TRUE(context->setTensorAddress("z_out", d_z_out.data()));
    ASSERT_TRUE(context->enqueueV3(stream.stream));
    ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);
  }

  EXPECT_TRUE(session->CheckStatus().HasValue());
  session->Stop();
}

TEST(WindowedMoePluginTest, UnboundRuntimePluginFailsEnqueue) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  EnsureWindowedMoePluginsRegistered();
  QuietLogger logger;
  const ExpertRecordLayout layout = ExpertRecordLayout::Canonical(
      /*num_experts=*/16, /*ffw_dim=*/64, /*latent_dim=*/64,
      /*weight_bits=*/2, /*zero_point_offset=*/1.5f);
  constexpr int32_t kWindow = 4;

  const std::vector<uint8_t> plan = BuildRouterAndMoeEngine(
      layout, kWindow, /*ext_buf_id=*/12, /*router_bound=*/true,
      /*mark_state_in_place=*/false, logger);
  ASSERT_FALSE(plan.empty());

  // Deserialize with NO runtime-local bound creators (uses global unbound).
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(
      runtime->deserializeCudaEngine(plan.data(), plan.size()));
  ASSERT_NE(engine, nullptr);
  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);

  StreamGuard stream;
  DeviceBuffer<float> d_logits(layout.num_experts);
  DeviceBuffer<int32_t> d_state_in(kWindow + 1);
  DeviceBuffer<int32_t> d_state_out(kWindow + 1);
  DeviceBuffer<float> d_z_in(layout.latent_dim);
  DeviceBuffer<float> d_z_out(layout.latent_dim);

  ASSERT_TRUE(context->setTensorAddress("logits", d_logits.data()));
  ASSERT_TRUE(context->setTensorAddress("window_state_in", d_state_in.data()));
  ASSERT_TRUE(
      context->setTensorAddress("window_state_out", d_state_out.data()));
  ASSERT_TRUE(context->setTensorAddress("z_in", d_z_in.data()));
  ASSERT_TRUE(context->setTensorAddress("z_out", d_z_out.data()));

  // Unbound runtime plugins MUST fail enqueue (never silent no-op).
  EXPECT_FALSE(context->enqueueV3(stream.stream));
}

TEST(WindowedMoePluginTest, WholeGraphCaptureDecodeMatchesReference) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  EnsureWindowedMoePluginsRegistered();
  QuietLogger logger;
  const ExpertRecordLayout layout = ExpertRecordLayout::Canonical(
      /*num_experts=*/24, /*ffw_dim=*/64, /*latent_dim=*/64,
      /*weight_bits=*/2, /*zero_point_offset=*/1.5f);
  constexpr int32_t kWindow = 8;
  constexpr uint32_t kExtId = 13;
  constexpr uint64_t kSeed = 0x7777ULL;

  const std::vector<uint8_t> plan = BuildRouterAndMoeEngine(
      layout, kWindow, kExtId, /*router_bound=*/true,
      /*mark_state_in_place=*/true, logger);
  ASSERT_FALSE(plan.empty());

  MoeStreamSessionConfig cfg;
  cfg.enable_calibration = true;
  cfg.io_threads = 4;
  FakeExpertRecordSource* raw_source = nullptr;
  auto session = Must(MoeStreamSession::Create(
      cfg,
      [&raw_source, kSeed](uint32_t /*id*/, const ExpertRecordLayout& l,
                           uint64_t /*bank_len*/, IoExecutor* exec)
          -> Expected<std::unique_ptr<ExpertRecordSource>> {
        auto src = std::make_unique<FakeExpertRecordSource>(l, kSeed, exec);
        raw_source = src.get();
        return std::unique_ptr<ExpertRecordSource>(std::move(src));
      },
      CreateCudaMoeStreamDeviceBackend()));

  SessionBinder binder(session);
  auto router_creator = NewWindowedRouterSelectCreator(&binder);
  auto moe_creator = NewWindowedMoeCreator(&binder);

  {
    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    ASSERT_NE(runtime, nullptr);
    ASSERT_TRUE(
        runtime->getPluginRegistry().registerCreator(*router_creator, ""));
    ASSERT_TRUE(runtime->getPluginRegistry().registerCreator(*moe_creator, ""));

    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(plan.data(), plan.size()));
    ASSERT_NE(engine, nullptr);
    std::unique_ptr<nvinfer1::IExecutionContext> context(
        engine->createExecutionContext());
    ASSERT_NE(context, nullptr);
    ASSERT_TRUE(session->WaitForCalibrationForTest());

    const std::string state_out_name =
        InPlaceStateOutputName("window_state_out", 1);

    StreamGuard stream;
    DeviceBuffer<float> d_logits(layout.num_experts);
    DeviceBuffer<int32_t> d_state(kWindow + 1);  // Shared in-place buffer.
    DeviceBuffer<float> d_z_in(layout.latent_dim);
    DeviceBuffer<float> d_z_out(layout.latent_dim);

    ASSERT_TRUE(context->setTensorAddress("logits", d_logits.data()));
    ASSERT_TRUE(context->setTensorAddress("window_state_in", d_state.data()));
    ASSERT_TRUE(
        context->setTensorAddress(state_out_name.c_str(), d_state.data()));
    ASSERT_TRUE(context->setTensorAddress("z_in", d_z_in.data()));
    ASSERT_TRUE(context->setTensorAddress("z_out", d_z_out.data()));

    // Capture full TensorRT context execution under Global capture mode.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(stream.stream, cudaStreamCaptureModeGlobal),
              cudaSuccess);
    ASSERT_TRUE(context->enqueueV3(stream.stream));
    ASSERT_EQ(cudaStreamEndCapture(stream.stream, &graph), cudaSuccess);
    ASSERT_NE(graph, nullptr);
    ASSERT_EQ(cudaGraphInstantiate(&graph_exec, graph, 0), cudaSuccess);

    std::vector<int32_t> state_ref(kWindow + 1, 0);
    d_state.CopyFromHost(state_ref.data(), state_ref.size(), stream.stream);

    WindowedRouterParams rparams;
    rparams.num_experts = static_cast<int32_t>(layout.num_experts);
    rparams.window_size = kWindow;
    rparams.rows = 1;
    rparams.initial_window_ids.resize(kWindow);
    std::iota(rparams.initial_window_ids.begin(),
              rparams.initial_window_ids.end(), 0);

    WindowedMoeParams mparams;
    mparams.layout = layout;
    mparams.window_size = kWindow;
    mparams.rows = 1;

    SyntheticRandom rng(kSeed + 101);
    std::vector<float> logits(layout.num_experts);
    std::vector<float> z_in(layout.latent_dim);
    std::vector<int32_t> state_gpu(kWindow + 1);
    std::vector<int32_t> trace_ref(kWindow + 1);
    std::vector<float> weights_ref(kWindow);
    std::vector<float> z_out_ref(layout.latent_dim);
    std::vector<float> z_out_got(layout.latent_dim);
    std::vector<uint8_t> rec_scratch;

    for (int step = 0; step < 40; ++step) {
      for (float& v : logits) v = rng.NextFloat(-2.0f, 2.0f);
      for (float& v : z_in) v = rng.NextFloat(-1.0f, 1.0f);
      if (step % 5 == 0 && step > 0) {
        const uint32_t slot = static_cast<uint32_t>(state_ref[kWindow]) %
                              static_cast<uint32_t>(kWindow);
        logits[state_ref[slot]] = 12.0f;
      }

      d_logits.CopyFromHost(logits.data(), logits.size(), stream.stream);
      d_z_in.CopyFromHost(z_in.data(), z_in.size(), stream.stream);
      ASSERT_EQ(cudaGraphLaunch(graph_exec, stream.stream), cudaSuccess);
      d_state.CopyToHost(state_gpu.data(), state_gpu.size(), stream.stream);
      d_z_out.CopyToHost(z_out_got.data(), z_out_got.size(), stream.stream);
      ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);

      WindowedRouterSelect(rparams, logits.data(), layout.num_experts,
                           state_ref.data(), state_ref.data(), trace_ref.data(),
                           weights_ref.data());
      WindowedMoeReference(
          mparams,
          [&](uint32_t expert) -> const uint8_t* {
            rec_scratch = raw_source->ExpectedRecord(expert);
            return rec_scratch.data();
          },
          z_in.data(), trace_ref.data(), weights_ref.data(), z_out_ref.data());

      ASSERT_EQ(state_gpu, state_ref) << "step=" << step;
      float max_ref = 0.0f;
      for (float v : z_out_ref) max_ref = std::max(max_ref, std::fabs(v));
      const float bound = 1e-3f * std::max(1.0f, max_ref);
      for (size_t i = 0; i < z_out_got.size(); ++i) {
        EXPECT_NEAR(z_out_got[i], z_out_ref[i], bound)
            << "step=" << step << " i=" << i;
      }
    }

    EXPECT_EQ(cudaGraphExecDestroy(graph_exec), cudaSuccess);
    EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  }

  EXPECT_TRUE(session->CheckStatus().HasValue());
  session->Stop();
}

TEST(WindowedMoePluginTest, StateOutputIsMarkedInPlace) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  EnsureWindowedMoePluginsRegistered();
  QuietLogger logger;
  const ExpertRecordLayout layout = ExpertRecordLayout::Canonical(
      /*num_experts=*/16, /*ffw_dim=*/64, /*latent_dim=*/64,
      /*weight_bits=*/2, /*zero_point_offset=*/1.5f);
  constexpr int32_t kWindow = 4;

  // Build engine with unbound router (`bound = false`) and state output named
  // via InPlaceStateOutputName("window_state_out", 1).
  std::unique_ptr<nvinfer1::IBuilder> builder(
      nvinfer1::createInferBuilder(logger));
  ASSERT_NE(builder, nullptr);
  std::unique_ptr<nvinfer1::INetworkDefinition> network(
      builder->createNetworkV2(0));
  ASSERT_NE(network, nullptr);

  auto* logits = network->addInput(
      "logits", nvinfer1::DataType::kFLOAT,
      nvinfer1::Dims3{1, 1, static_cast<int32_t>(layout.num_experts)});
  auto* state_in = network->addInput(
      "window_state_in", nvinfer1::DataType::kINT32,
      nvinfer1::Dims2{1, kWindow + 1});
  ASSERT_NE(logits, nullptr);
  ASSERT_NE(state_in, nullptr);

  WindowedRouterSelectPluginParams rparams;
  rparams.experts = static_cast<int32_t>(layout.num_experts);
  rparams.window = kWindow;
  rparams.rows = 1;
  rparams.combine = 0;
  rparams.logits_type = 0;
  rparams.bound = false;
  std::unique_ptr<nvinfer1::IPluginV3> rplugin(
      CreateWindowedRouterSelectPlugin(rparams));
  ASSERT_NE(rplugin, nullptr);

  nvinfer1::ITensor* r_inputs[2] = {logits, state_in};
  auto* r_layer =
      tensorrt_rtx_1_5_0_99::AddPluginV3(*network, r_inputs, 2, *rplugin);
  ASSERT_NE(r_layer, nullptr);
  const std::string in_place_name =
      InPlaceStateOutputName("window_state_out", /*input=*/1);
  r_layer->getOutput(0)->setName(in_place_name.c_str());
  r_layer->getOutput(1)->setName("window_trace");
  r_layer->getOutput(2)->setName("combine_weights");
  network->markOutput(*r_layer->getOutput(0));
  network->markOutput(*r_layer->getOutput(1));
  network->markOutput(*r_layer->getOutput(2));

  std::unique_ptr<nvinfer1::IBuilderConfig> config(
      builder->createBuilderConfig());
  std::unique_ptr<nvinfer1::IHostMemory> plan(
      builder->buildSerializedNetwork(*network, *config));
  ASSERT_NE(plan, nullptr);

  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  std::unique_ptr<nvinfer1::ICudaEngine> engine(
      runtime->deserializeCudaEngine(plan->data(), plan->size()));
  ASSERT_NE(engine, nullptr);

  // Verify the serialized engine preserves the in-place state output mark.
  int state_in_idx = -1;
  int marked_input = -1;
  int input_counter = 0;
  for (int32_t i = 0; i < engine->getNbIOTensors(); ++i) {
    const char* name = engine->getIOTensorName(i);
    if (engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT) {
      if (std::string(name) == "window_state_in") state_in_idx = input_counter;
      ++input_counter;
    } else if (InPlaceStateInput(name) >= 0) {
      marked_input = InPlaceStateInput(name);
    }
  }
  EXPECT_EQ(state_in_idx, 1);
  EXPECT_EQ(marked_input, state_in_idx);

  // Execute with input & output aliased to one device buffer across 8 steps.
  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);

  StreamGuard stream;
  DeviceBuffer<float> d_logits(layout.num_experts);
  DeviceBuffer<int32_t> d_state(kWindow + 1);
  DeviceBuffer<int32_t> d_trace(kWindow + 1);
  DeviceBuffer<float> d_weights(kWindow);

  ASSERT_TRUE(context->setTensorAddress("logits", d_logits.data()));
  ASSERT_TRUE(context->setTensorAddress("window_state_in", d_state.data()));
  ASSERT_TRUE(
      context->setTensorAddress(in_place_name.c_str(), d_state.data()));
  ASSERT_TRUE(context->setTensorAddress("window_trace", d_trace.data()));
  ASSERT_TRUE(context->setTensorAddress("combine_weights", d_weights.data()));

  std::vector<int32_t> state_ref(kWindow + 1, 0);
  std::vector<int32_t> state_gpu(kWindow + 1, 0);
  d_state.CopyFromHost(state_gpu.data(), state_gpu.size(), stream.stream);

  WindowedRouterParams ref_params;
  ref_params.num_experts = static_cast<int32_t>(layout.num_experts);
  ref_params.window_size = kWindow;
  ref_params.rows = 1;
  ref_params.initial_window_ids = {0, 1, 2, 3};

  SyntheticRandom rng(404);
  std::vector<float> logits_h(layout.num_experts);
  std::vector<int32_t> trace_ref(kWindow + 1);
  std::vector<float> weights_ref(kWindow);
  for (int step = 0; step < 8; ++step) {
    for (float& v : logits_h) v = rng.NextFloat(-2.0f, 2.0f);
    d_logits.CopyFromHost(logits_h.data(), logits_h.size(), stream.stream);
    ASSERT_TRUE(context->enqueueV3(stream.stream));
    d_state.CopyToHost(state_gpu.data(), state_gpu.size(), stream.stream);
    ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);

    WindowedRouterSelect(ref_params, logits_h.data(), layout.num_experts,
                         state_ref.data(), state_ref.data(), trace_ref.data(),
                         weights_ref.data());
    ASSERT_EQ(state_gpu, state_ref) << "step=" << step;
  }
}

}  // namespace
}  // namespace litert::nvidia
