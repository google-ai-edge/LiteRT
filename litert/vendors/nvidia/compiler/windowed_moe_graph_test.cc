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

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>  // NOLINT(build/c++11)
#include <numeric>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_expected.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/cache_layout.h"
#include "litert/vendors/nvidia/compiler/slot_network.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "litert/vendors/nvidia/compiler/windowed_moe_op.h"
#include "litert/vendors/nvidia/compiler/windowed_moe_plugin.h"
#include "litert/vendors/nvidia/compiler/windowed_router_anchor.h"
#include "litert/vendors/nvidia/dispatch/moe_stream_session.h"
#include "NvInfer.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/moe_stream_mailbox.h"
#include "litert/vendors/nvidia/windows_compat.h"
#include "weight_loader/streaming/expert_record_layout.h"
#include "weight_loader/streaming/expert_record_source.h"
#include "weight_loader/streaming/io_executor.h"
#include "weight_loader/streaming/stream_packing.h"
#include "weight_loader/streaming/testing/fake_expert_record_source.h"
#include "weight_loader/streaming/testing/synthetic_expert_bank.h"
#include "weight_loader/streaming/windowed_moe_reference.h"
#include "weight_loader/streaming/windowed_op_schema.h"
#include "weight_loader/streaming/windowed_router.h"
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia {
namespace {

using ::weight_loader::streaming::ExpertRecordLayout;
using ::weight_loader::streaming::ExpertRecordSource;
using ::weight_loader::streaming::IoExecutor;
using ::weight_loader::streaming::kExpertRecordsPackingV1;
using ::weight_loader::streaming::kWindowedMoeOp;
using ::weight_loader::streaming::kWindowedRouterSelectOp;
using ::weight_loader::streaming::SerializeWindowedMoe;
using ::weight_loader::streaming::SerializeWindowedRouterSelect;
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
      std::fprintf(stderr, "[WindowedMoeGraphTest][ERR] %s\n", msg);
    }
  }
};

struct SwitchGuard {
  explicit SwitchGuard(int32_t mode) {
    SetWindowedMoeSwitchOverrideForTest(mode);
  }
  ~SwitchGuard() { SetWindowedMoeSwitchOverrideForTest(-1); }
};

void SetCustomOrComposite(LiteRtOpT& op, bool as_composite,
                          const std::string& name,
                          const std::vector<uint8_t>& attrs) {
  if (as_composite) {
    op.SetOpCode(kLiteRtOpCodeShloComposite);
    tflite::StableHLOCompositeOptionsT comp;
    comp.name = name;
    comp.decomposition_subgraph_index = -1;
    comp.version = 1;
    comp.composite_attributes = attrs;
    tflite::BuiltinOptions2Union u;
    u.Set(std::move(comp));
    ::litert::internal::SetTflOptions2(op, std::move(u));
  } else {
    op.SetOpCode(kLiteRtOpCodeTflCustom);
    op.SetCustomCode(name);
    op.SetCustomOptions(attrs.data(), attrs.size());
  }
}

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

class TrackingSessionBinder final : public MoeStreamBinder {
 public:
  explicit TrackingSessionBinder(std::shared_ptr<MoeStreamSession> session)
      : session_(std::move(session)) {}

  std::shared_ptr<void> Bind(const GroupSpec& spec,
                             LiteRtNvidiaMoeStreamGroup* group,
                             std::string* error) noexcept override {
    if (group == nullptr || session_ == nullptr) {
      if (error != nullptr) *error = "null group or session";
      return nullptr;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (spec.bank_length == 0 && spec.layout.record_stride == 0) {
      router_binds_.push_back(spec.external_buffer_id);
      auto it = handles_.find(spec.external_buffer_id);
      if (it == handles_.end()) {
        if (error != nullptr) *error = "group not attached";
        return nullptr;
      }
      Fill(it->second, group);
      return it->second.owner();
    }
    moe_binds_.push_back(spec.external_buffer_id);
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
    Fill(handle_or.Value(), group);
    return handle_or.Value().owner();
  }

  std::vector<uint32_t> router_binds() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return router_binds_;
  }
  std::vector<uint32_t> moe_binds() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return moe_binds_;
  }
  MoeStreamSession::GroupHandle HandleFor(uint32_t ext_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = handles_.find(ext_id);
    return it != handles_.end() ? it->second : MoeStreamSession::GroupHandle{};
  }

 private:
  static void Fill(const MoeStreamSession::GroupHandle& h,
                   LiteRtNvidiaMoeStreamGroup* out) {
    out->mailbox = h.device_mailbox();
    out->shadow = h.device_shadow();
    out->host_ring = h.device_host_ring();
    out->device_ring = h.device_ring();
  }

  std::shared_ptr<MoeStreamSession> session_;
  mutable std::mutex mutex_;
  std::vector<uint32_t> router_binds_;
  std::vector<uint32_t> moe_binds_;
  std::unordered_map<uint32_t, MoeStreamSession::GroupHandle> handles_;
};

struct PairedWindowedGraph {
  LiteRtModelT model;
  LiteRtSubgraphT* sg = nullptr;
  LiteRtOpT* router_op = nullptr;
  LiteRtOpT* moe_op = nullptr;
  WindowedMoeStreamSourceMap stream_sources;
  ExpertRecordLayout layout;
  int32_t window = 4;
  uint32_t external_buffer_id = 23;

  void Build(bool as_composite, bool register_stream_source) {
    layout = ExpertRecordLayout::Canonical(
        /*num_experts=*/16, /*ffw_dim=*/64, /*latent_dim=*/64,
        /*weight_bits=*/2, /*zero_point_offset=*/1.5f);
    sg = &model.EmplaceSubgraph();

    auto make_t = [&](const std::string& name, LiteRtElementType dtype,
                      std::vector<int32_t> dims) -> LiteRtTensorT& {
      auto& t = sg->EmplaceTensor();
      t.SetName(name);
      t.SetType(MakeRankedTensorType(dtype, std::move(dims)));
      return t;
    };

    auto& logits = make_t("router_logits", kLiteRtElementTypeFloat32,
                          {1, 1, static_cast<int32_t>(layout.num_experts)});
    auto& state_in =
        make_t("window_state_in", kLiteRtElementTypeInt32, {1, window + 1});
    auto& z_in = make_t("z_in", kLiteRtElementTypeFloat32,
                        {1, 1, static_cast<int32_t>(layout.latent_dim)});
    sg->Inputs().push_back(&logits);
    sg->Inputs().push_back(&state_in);
    sg->Inputs().push_back(&z_in);

    auto& state_out =
        make_t("window_state_out", kLiteRtElementTypeInt32, {1, window + 1});
    auto& trace = make_t("window_trace", kLiteRtElementTypeInt32, {1, window + 1});
    auto& weights =
        make_t("combine_weights", kLiteRtElementTypeFloat32, {1, window});
    auto& bank = make_t("expert_bank", kLiteRtElementTypeUInt8,
                        {static_cast<int32_t>(layout.num_experts),
                         static_cast<int32_t>(layout.record_stride)});
    auto& z_out = make_t("z_out", kLiteRtElementTypeFloat32,
                         {1, 1, static_cast<int32_t>(layout.latent_dim)});

    // Streamed bank constant: size-0 model buffer, identified by BufferId().
    SetWeightsFromUnownedBuffer(bank.Weights(), ::litert::BufferRef<uint8_t>());
    if (register_stream_source) {
      const int32_t model_buf_id =
          static_cast<int32_t>(bank.Weights().GetBufferId());
      WindowedMoeStreamSourceEntry entry;
      entry.external_buffer_id = external_buffer_id;
      entry.model_buffer_id = model_buf_id;
      entry.length = layout.bank_bytes();
      entry.packing = kExpertRecordsPackingV1;
      stream_sources[model_buf_id] = entry;
    }

    WindowedRouterParams rp;
    rp.num_experts = static_cast<int32_t>(layout.num_experts);
    rp.window_size = window;
    rp.rows = 1;
    rp.combine = WindowedRouterParams::kSqrtSoftmax;
    rp.initial_window_ids = {0, 1, 2, 3};
    router_op = &sg->EmplaceOp();
    SetCustomOrComposite(*router_op, as_composite, kWindowedRouterSelectOp,
                         SerializeWindowedRouterSelect(rp));
    ::litert::internal::AttachInput(&logits, *router_op);
    ::litert::internal::AttachInput(&state_in, *router_op);
    ::litert::internal::AttachOutput(&state_out, *router_op);
    ::litert::internal::AttachOutput(&trace, *router_op);
    ::litert::internal::AttachOutput(&weights, *router_op);

    WindowedMoeParams mp;
    mp.layout = layout;
    mp.window_size = window;
    mp.rows = 1;
    moe_op = &sg->EmplaceOp();
    SetCustomOrComposite(*moe_op, as_composite, kWindowedMoeOp,
                         SerializeWindowedMoe(mp));
    ::litert::internal::AttachInput(&z_in, *moe_op);
    ::litert::internal::AttachInput(&trace, *moe_op);
    ::litert::internal::AttachInput(&weights, *moe_op);
    ::litert::internal::AttachInput(&bank, *moe_op);
    ::litert::internal::AttachOutput(&z_out, *moe_op);

    sg->Outputs().push_back(&state_out);
    sg->Outputs().push_back(&z_out);
  }

  litert::compiler::Subgraph SubgraphView() const {
    return litert::compiler::Subgraph(LrtGetCompilerContext(), sg);
  }
  litert::compiler::Op RouterOpView() const {
    return litert::compiler::Op(LrtGetCompilerContext(), router_op);
  }
  litert::compiler::Op MoeOpView() const {
    return litert::compiler::Op(LrtGetCompilerContext(), moe_op);
  }
};

// ---------------------------------------------------------------------------
// Required N5 graph lowering test cases (§12.2)
// ---------------------------------------------------------------------------

TEST(WindowedMoeGraphTest, LowersBothOpsFromCustomAndCompositeForms) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  EnsureWindowedMoePluginsRegistered();
  QuietLogger logger;

  for (bool as_composite : {false, true}) {
    PairedWindowedGraph g;
    g.Build(as_composite, /*register_stream_source=*/true);
    ScopedTensorRtWeightStreamSources scope(&g.stream_sources);

    EXPECT_TRUE(IsTensorRtOpSupported(g.RouterOpView()));
    EXPECT_TRUE(IsTensorRtOpSupported(g.MoeOpView()));
    EXPECT_EQ(DescribeTrackedTensorRtOp(g.RouterOpView()).reject_reason,
              nullptr);
    EXPECT_EQ(DescribeTrackedTensorRtOp(g.MoeOpView()).reject_reason, nullptr);

    auto built = Must(BuildTensorRtEngine(g.SubgraphView()));
    ASSERT_FALSE(built.engine.empty());
    ASSERT_EQ(built.input_names.size(), 3u);
    ASSERT_EQ(built.output_names.size(), 2u);
    // window_state_out is marked in place of input 1 (window_state_in).
    EXPECT_EQ(InPlaceStateInput(built.output_names[0]), 1);

    // Execute the lowered engine end-to-end and verify against CPU reference.
    constexpr uint64_t kSeed = 0x55aaULL;
    MoeStreamSessionConfig cfg;
    cfg.enable_calibration = false;
    cfg.io_threads = 2;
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

    TrackingSessionBinder binder(session);
    auto r_creator = NewWindowedRouterSelectCreator(&binder);
    auto m_creator = NewWindowedMoeCreator(&binder);

    {
      std::unique_ptr<nvinfer1::IRuntime> runtime(
          nvinfer1::createInferRuntime(logger));
      ASSERT_TRUE(runtime->getPluginRegistry().registerCreator(*r_creator, ""));
      ASSERT_TRUE(runtime->getPluginRegistry().registerCreator(*m_creator, ""));
      std::unique_ptr<nvinfer1::ICudaEngine> engine(
          runtime->deserializeCudaEngine(built.engine.data(),
                                         built.engine.size()));
      ASSERT_NE(engine, nullptr);
      std::unique_ptr<nvinfer1::IExecutionContext> context(
          engine->createExecutionContext());
      ASSERT_NE(context, nullptr);

      StreamGuard stream;
      DeviceBuffer<float> d_logits(g.layout.num_experts);
      DeviceBuffer<int32_t> d_state(g.window + 1);
      DeviceBuffer<float> d_z_in(g.layout.latent_dim);
      DeviceBuffer<float> d_z_out(g.layout.latent_dim);

      std::vector<float> logits(g.layout.num_experts, -0.5f);
      logits[7] = 5.0f;
      std::vector<int32_t> state_ref(g.window + 1, 0);
      std::vector<float> z_in(g.layout.latent_dim, 0.3f);
      d_logits.CopyFromHost(logits.data(), logits.size(), stream.stream);
      d_state.CopyFromHost(state_ref.data(), state_ref.size(), stream.stream);
      d_z_in.CopyFromHost(z_in.data(), z_in.size(), stream.stream);

      ASSERT_TRUE(context->setTensorAddress(built.input_names[0].c_str(),
                                            d_logits.data()));
      ASSERT_TRUE(context->setTensorAddress(built.input_names[1].c_str(),
                                            d_state.data()));
      ASSERT_TRUE(context->setTensorAddress(built.input_names[2].c_str(),
                                            d_z_in.data()));
      ASSERT_TRUE(context->setTensorAddress(built.output_names[0].c_str(),
                                            d_state.data()));
      ASSERT_TRUE(context->setTensorAddress(built.output_names[1].c_str(),
                                            d_z_out.data()));
      ASSERT_TRUE(context->enqueueV3(stream.stream));

      std::vector<int32_t> state_got(g.window + 1);
      std::vector<float> z_out_got(g.layout.latent_dim);
      d_state.CopyToHost(state_got.data(), state_got.size(), stream.stream);
      d_z_out.CopyToHost(z_out_got.data(), z_out_got.size(), stream.stream);
      ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);

      WindowedRouterParams rp;
      rp.num_experts = static_cast<int32_t>(g.layout.num_experts);
      rp.window_size = g.window;
      rp.rows = 1;
      rp.initial_window_ids = {0, 1, 2, 3};
      std::vector<int32_t> trace_ref(g.window + 1);
      std::vector<float> weights_ref(g.window);
      WindowedRouterSelect(rp, logits.data(), g.layout.num_experts,
                           state_ref.data(), state_ref.data(), trace_ref.data(),
                           weights_ref.data());
      EXPECT_EQ(state_got, state_ref);

      WindowedMoeParams mp;
      mp.layout = g.layout;
      mp.window_size = g.window;
      mp.rows = 1;
      std::vector<float> z_out_ref(g.layout.latent_dim);
      std::vector<uint8_t> rec_scratch;
      WindowedMoeReference(
          mp,
          [&](uint32_t e) -> const uint8_t* {
            rec_scratch = raw_source->ExpectedRecord(e);
            return rec_scratch.data();
          },
          z_in.data(), trace_ref.data(), weights_ref.data(), z_out_ref.data());
      float max_ref = 0.0f;
      for (float v : z_out_ref) max_ref = std::max(max_ref, std::fabs(v));
      const float bound = 3e-2f * std::max(1.0f, max_ref);
      for (size_t i = 0; i < z_out_got.size(); ++i) {
        EXPECT_NEAR(z_out_got[i], z_out_ref[i], bound);
      }
    }
    EXPECT_TRUE(session->CheckStatus().HasValue());
    session->Stop();
  }
}

TEST(WindowedMoeGraphTest, PairsRouterWithItsMoeOp) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  EnsureWindowedMoePluginsRegistered();
  QuietLogger logger;

  PairedWindowedGraph g;
  g.external_buffer_id = 77;
  g.Build(/*as_composite=*/false, /*register_stream_source=*/true);
  ScopedTensorRtWeightStreamSources scope(&g.stream_sources);

  auto built = Must(BuildTensorRtEngine(g.SubgraphView()));
  ASSERT_FALSE(built.engine.empty());

  MoeStreamSessionConfig cfg;
  cfg.enable_calibration = false;
  cfg.io_threads = 2;
  auto session = Must(MoeStreamSession::Create(
      cfg,
      [](uint32_t /*id*/, const ExpertRecordLayout& l, uint64_t /*bank_len*/,
         IoExecutor* exec) -> Expected<std::unique_ptr<ExpertRecordSource>> {
        return std::unique_ptr<ExpertRecordSource>(
            std::make_unique<FakeExpertRecordSource>(l, /*seed=*/99, exec));
      },
      CreateCudaMoeStreamDeviceBackend()));

  TrackingSessionBinder binder(session);
  auto r_creator = NewWindowedRouterSelectCreator(&binder);
  auto m_creator = NewWindowedMoeCreator(&binder);

  {
    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    ASSERT_TRUE(runtime->getPluginRegistry().registerCreator(*r_creator, ""));
    ASSERT_TRUE(runtime->getPluginRegistry().registerCreator(*m_creator, ""));
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(built.engine.data(),
                                       built.engine.size()));
    ASSERT_NE(engine, nullptr);
    std::unique_ptr<nvinfer1::IExecutionContext> context(
        engine->createExecutionContext());
    ASSERT_NE(context, nullptr);

    // Both plugins must bind to the exact paired external_buffer_id (77).
    EXPECT_EQ(binder.moe_binds(), (std::vector<uint32_t>{77u}));
    EXPECT_EQ(binder.router_binds(), (std::vector<uint32_t>{77u}));
  }
  session->Stop();
}

TEST(WindowedMoeGraphTest, UnpairedRouterIsUnbound) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  EnsureWindowedMoePluginsRegistered();
  QuietLogger logger;

  // Build a partition containing ONLY odml.windowed_router_select (no MoE op).
  LiteRtModelT model;
  LiteRtSubgraphT& sg = model.EmplaceSubgraph();
  constexpr int32_t kE = 16;
  constexpr int32_t kK = 4;

  auto make_t = [&](const std::string& name, LiteRtElementType dtype,
                    std::vector<int32_t> dims) -> LiteRtTensorT& {
    auto& t = sg.EmplaceTensor();
    t.SetName(name);
    t.SetType(MakeRankedTensorType(dtype, std::move(dims)));
    return t;
  };
  auto& logits = make_t("router_logits", kLiteRtElementTypeFloat32, {1, 1, kE});
  auto& state_in =
      make_t("window_state_in", kLiteRtElementTypeInt32, {1, kK + 1});
  auto& state_out =
      make_t("window_state_out", kLiteRtElementTypeInt32, {1, kK + 1});
  auto& trace = make_t("window_trace", kLiteRtElementTypeInt32, {1, kK + 1});
  auto& weights = make_t("combine_weights", kLiteRtElementTypeFloat32, {1, kK});
  sg.Inputs().push_back(&logits);
  sg.Inputs().push_back(&state_in);
  sg.Outputs().push_back(&state_out);
  sg.Outputs().push_back(&trace);
  sg.Outputs().push_back(&weights);

  WindowedRouterParams rp;
  rp.num_experts = kE;
  rp.window_size = kK;
  rp.rows = 1;
  rp.initial_window_ids = {0, 1, 2, 3};
  auto& rop = sg.EmplaceOp();
  SetCustomOrComposite(rop, /*as_composite=*/false, kWindowedRouterSelectOp,
                       SerializeWindowedRouterSelect(rp));
  ::litert::internal::AttachInput(&logits, rop);
  ::litert::internal::AttachInput(&state_in, rop);
  ::litert::internal::AttachOutput(&state_out, rop);
  ::litert::internal::AttachOutput(&trace, rop);
  ::litert::internal::AttachOutput(&weights, rop);

  WindowedMoeStreamSourceMap empty_sources;
  ScopedTensorRtWeightStreamSources scope(&empty_sources);
  auto built = Must(
      BuildTensorRtEngine(litert::compiler::Subgraph(LrtGetCompilerContext(),
                                                     &sg)));
  ASSERT_FALSE(built.engine.empty());

  // Deserialize with NO runtime-local bound creator: unbound router must
  // succeed and execute cleanly without any binder or session.
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  std::unique_ptr<nvinfer1::ICudaEngine> engine(
      runtime->deserializeCudaEngine(built.engine.data(), built.engine.size()));
  ASSERT_NE(engine, nullptr);
  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);

  StreamGuard stream;
  DeviceBuffer<float> d_logits(kE);
  DeviceBuffer<int32_t> d_state(kK + 1);
  DeviceBuffer<int32_t> d_trace(kK + 1);
  DeviceBuffer<float> d_weights(kK);

  std::vector<float> logits_h(kE, 0.0f);
  logits_h[11] = 8.0f;
  std::vector<int32_t> state_ref(kK + 1, 0);
  d_logits.CopyFromHost(logits_h.data(), logits_h.size(), stream.stream);
  d_state.CopyFromHost(state_ref.data(), state_ref.size(), stream.stream);

  ASSERT_TRUE(
      context->setTensorAddress(built.input_names[0].c_str(), d_logits.data()));
  ASSERT_TRUE(
      context->setTensorAddress(built.input_names[1].c_str(), d_state.data()));
  ASSERT_TRUE(
      context->setTensorAddress(built.output_names[0].c_str(), d_state.data()));
  ASSERT_TRUE(
      context->setTensorAddress(built.output_names[1].c_str(), d_trace.data()));
  ASSERT_TRUE(context->setTensorAddress(built.output_names[2].c_str(),
                                        d_weights.data()));
  ASSERT_TRUE(context->enqueueV3(stream.stream));

  std::vector<int32_t> state_got(kK + 1);
  d_state.CopyToHost(state_got.data(), state_got.size(), stream.stream);
  ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);

  std::vector<int32_t> trace_ref(kK + 1);
  std::vector<float> weights_ref(kK);
  WindowedRouterSelect(rp, logits_h.data(), kE, state_ref.data(),
                       state_ref.data(), trace_ref.data(), weights_ref.data());
  EXPECT_EQ(state_got, state_ref);
}

TEST(WindowedMoeGraphTest, DeclinesWhenBankIsNotStreamed) {
  PairedWindowedGraph g;
  g.Build(/*as_composite=*/false, /*register_stream_source=*/false);
  ScopedTensorRtWeightStreamSources scope(&g.stream_sources);

  EXPECT_FALSE(IsTensorRtOpSupported(g.MoeOpView()));
  const TensorRtTrackedOp tracked = DescribeTrackedTensorRtOp(g.MoeOpView());
  EXPECT_STREQ(tracked.kind, kWindowedMoeOp);
  EXPECT_STREQ(tracked.reject_reason, "bank_not_streamed");
}

TEST(WindowedMoeGraphTest, SwitchOffDeclines) {
  SwitchGuard guard(0);
  for (bool as_composite : {false, true}) {
    PairedWindowedGraph g;
    g.Build(as_composite, /*register_stream_source=*/true);
    ScopedTensorRtWeightStreamSources scope(&g.stream_sources);

    EXPECT_FALSE(IsTensorRtOpSupported(g.RouterOpView()));
    EXPECT_FALSE(IsTensorRtOpSupported(g.MoeOpView()));

    const TensorRtTrackedOp r_tracked =
        DescribeTrackedTensorRtOp(g.RouterOpView());
    EXPECT_STREQ(r_tracked.kind, kWindowedRouterSelectOp);
    EXPECT_STREQ(r_tracked.reject_reason, "switch_off");

    const TensorRtTrackedOp m_tracked =
        DescribeTrackedTensorRtOp(g.MoeOpView());
    EXPECT_STREQ(m_tracked.kind, kWindowedMoeOp);
    EXPECT_STREQ(m_tracked.reject_reason, "switch_off");
  }
}

// ---------------------------------------------------------------------------
// The ASAP anchor of windowed_router_select (windowed_router_anchor.h): the
// router runs ahead of the trunk between it and its MoE layer, in the engine's
// layer order and in the order one enqueue runs its layers, and the engine's
// outputs are the same bits with and without it.
// ---------------------------------------------------------------------------

// Sets (or with nullptr, unsets) a variable for a scope: the builder reads
// its variables when it builds.
class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value) : name_(name) {
    if (const char* previous = std::getenv(name_)) {
      had_previous_ = true;
      previous_ = previous;
    }
    if (value != nullptr) {
      setenv(name_, value, 1);
    } else {
      unsetenv(name_);
    }
  }
  ~ScopedEnv() {
    if (had_previous_) {
      setenv(name_, previous_.c_str(), 1);
    } else {
      unsetenv(name_);
    }
  }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;

 private:
  const char* name_;
  bool had_previous_ = false;
  std::string previous_;
};

constexpr char kFuseGemvGroupsVariable[] =
    "LITERT_NVIDIA_TENSORRT_FUSE_GEMV_GROUPS";
constexpr char kDecodeAuxStreamsVariable[] =
    "LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_DECODE";
// The names the builder gives its layers, each followed by a number that it
// counts up in the order it lowers the ops: the anchor's layers (and of them
// its select), the routers, the MoE layers, and the GEMV plugin layers of
// FULLY_CONNECTED ops, "cuda_subbyte_gemv_<weights tensor>_trt_<number>" for
// one op and "cuda_subbyte_gemv_group_..." for a group of them.
constexpr char kAnchorLayerName[] = "windowed_router_asap_anchor";
constexpr char kAnchorSelectLayerPrefix[] = "windowed_router_asap_anchor_trt_";
constexpr char kRouterLayerPrefix[] = "windowed_router_select_trt_";
constexpr char kMoeLayerPrefix[] = "windowed_moe_trt_";
constexpr char kGemvLayerPrefix[] = "cuda_subbyte_gemv_";
constexpr char kGemvGroupLayerPrefix[] = "cuda_subbyte_gemv_group_";
constexpr char kBuilderNumberPrefix[] = "_trt_";
// How TensorRT names a node it fuses layers into, after the kinds of those
// layers ("__myl_SlicSlicEqlGtrLtOrOrReshSele_myl0_4" for an anchor's), and
// the part of such a name that a select layer adds.
constexpr char kFusedLayerPrefix[] = "__myl_";
constexpr char kFusedSelectPart[] = "Sele";

// A decode step with a trunk between each router and its MoE layer, of
// FULLY_CONNECTED ops over constant INT4 per-channel weights, each of which
// lowers to a CUDA subbyte GEMV plugin layer:
//
//   x0 = FC_pre(decode_hidden)       // without it, x0 is the input itself
//   lg = FC_router(x0)
//   (st, tr, w) = windowed_router_select(lg, decode_window_state)
//   t1 = FC_1(x0); t2 = FC_2(t1); t3 = FC_3(t2); t4 = FC_4(t3)
//   z  = windowed_moe(t4, tr, w, bank)
//
// and with two groups the same again from z. FC_router and FC_1 share their
// input, so by default they lower to one GEMV group plugin, an ancestor of the
// router that must not be rewired to the router's output.
struct AnchorTrunkGraph {
  static constexpr int32_t kExperts = 16;
  static constexpr int32_t kHidden = 64;
  static constexpr int32_t kWindow = 4;
  static constexpr int32_t kTrunkOps = 4;

  struct GroupOps {
    uint32_t external_buffer_id = 0;
  };

  LiteRtModelT model;
  LiteRtSubgraphT* sg = nullptr;
  WindowedMoeStreamSourceMap stream_sources;
  ExpertRecordLayout layout;
  std::vector<GroupOps> groups;
  // The packed weights and scales the model's tensors alias.
  std::deque<std::vector<uint8_t>> packed;

  LiteRtTensorT& Tensor(const std::string& name, LiteRtElementType type,
                        std::vector<int32_t> dims) {
    auto& tensor = sg->EmplaceTensor();
    tensor.SetName(name);
    tensor.SetType(MakeRankedTensorType(type, std::move(dims)));
    return tensor;
  }

  // output = FULLY_CONNECTED(input, INT4 [rows, kHidden] weights of `seed`).
  void FullyConnected(const std::string& name, LiteRtTensorT& input,
                      LiteRtTensorT& output, int32_t rows, uint32_t seed,
                      float scale) {
    std::vector<uint8_t> nibbles((static_cast<size_t>(rows) * kHidden + 1) / 2,
                                 0);
    uint32_t state = seed;
    for (size_t i = 0; i < static_cast<size_t>(rows) * kHidden; ++i) {
      state = state * 1664525u + 1013904223u;
      const uint8_t nibble = static_cast<uint8_t>(state >> 28);  // [-8, 7]
      nibbles[i / 2] |= i % 2 == 0 ? nibble : nibble << 4;
    }
    packed.push_back(std::move(nibbles));
    auto& weights =
        Tensor(name + "_weights", kLiteRtElementTypeInt4, {rows, kHidden});
    SetWeightsFromUnownedBuffer(
        weights.Weights(), ::litert::BufferRef<uint8_t>(packed.back().data(),
                                                        packed.back().size()));
    std::vector<float> scales(rows);
    for (int32_t row = 0; row < rows; ++row) {
      scales[row] = scale * (1.0f + 0.03125f * static_cast<float>(row % 5));
    }
    const std::vector<int64_t> zero_points(rows, 0);
    weights.SetQarams(MakePerChannelQuantization(scales, zero_points,
                                                 /*quantized_dim=*/0, weights));
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflFullyConnected);
    tflite::FullyConnectedOptionsT fc_options;
    fc_options.keep_num_dims = true;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(fc_options));
    ::litert::internal::SetTflOptions(op, std::move(options));
    ::litert::internal::AttachInput(&input, op);
    ::litert::internal::AttachInput(&weights, op);
    ::litert::internal::AttachOutput(&output, op);
  }

  void Build(bool with_pre, int num_groups) {
    layout = ExpertRecordLayout::Canonical(
        /*num_experts=*/kExperts, /*ffw_dim=*/64, /*latent_dim=*/kHidden,
        /*weight_bits=*/2, /*zero_point_offset=*/1.5f);
    sg = &model.EmplaceSubgraph();
    const auto f32 = kLiteRtElementTypeFloat32;
    const auto i32 = kLiteRtElementTypeInt32;
    auto& hidden = Tensor("decode_hidden", f32, {1, 1, kHidden});
    sg->Inputs().push_back(&hidden);
    std::vector<LiteRtTensorT*> states;
    for (int g = 0; g < num_groups; ++g) {
      states.push_back(&Tensor(g == 0
                                   ? "decode_window_state"
                                   : "decode_window_state_" + std::to_string(g),
                               i32, {1, kWindow + 1}));
      sg->Inputs().push_back(states.back());
    }
    LiteRtTensorT* x0 = &hidden;
    if (with_pre) {
      x0 = &Tensor("x0", f32, {1, 1, kHidden});
      FullyConnected("pre", hidden, *x0, kHidden, /*seed=*/7u, 0.025f);
    }
    std::vector<LiteRtTensorT*> states_out;
    for (int g = 0; g < num_groups; ++g) {
      const std::string tag = "_" + std::to_string(g);
      GroupOps ops;
      ops.external_buffer_id = 23u + 10u * static_cast<uint32_t>(g);
      auto& logits = Tensor("router_logits" + tag, f32, {1, 1, kExperts});
      FullyConnected("router" + tag, *x0, logits, kExperts,
                     /*seed=*/100u + 31u * g, 0.05f);

      auto& state_out = Tensor("window_state_out" + tag, i32, {1, kWindow + 1});
      auto& trace = Tensor("window_trace" + tag, i32, {1, kWindow + 1});
      auto& weights = Tensor("combine_weights" + tag, f32, {1, kWindow});
      WindowedRouterParams router_params;
      router_params.num_experts = kExperts;
      router_params.window_size = kWindow;
      router_params.rows = 1;
      router_params.combine = WindowedRouterParams::kSqrtSoftmax;
      router_params.initial_window_ids = {0, 1, 2, 3};
      router_params.lookahead_distance = kTrunkOps;
      auto& router = sg->EmplaceOp();
      SetCustomOrComposite(router, /*as_composite=*/false,
                           kWindowedRouterSelectOp,
                           SerializeWindowedRouterSelect(router_params));
      ::litert::internal::AttachInput(&logits, router);
      ::litert::internal::AttachInput(states[g], router);
      ::litert::internal::AttachOutput(&state_out, router);
      ::litert::internal::AttachOutput(&trace, router);
      ::litert::internal::AttachOutput(&weights, router);
      states_out.push_back(&state_out);

      LiteRtTensorT* value = x0;
      for (int i = 0; i < kTrunkOps; ++i) {
        const std::string name = "trunk" + tag + "_" + std::to_string(i + 1);
        auto& next = Tensor(name, f32, {1, 1, kHidden});
        FullyConnected(name, *value, next, kHidden,
                       /*seed=*/200u + 31u * g + i, 0.025f);
        value = &next;
      }

      auto& bank =
          Tensor("expert_bank" + tag, kLiteRtElementTypeUInt8,
                 {kExperts, static_cast<int32_t>(layout.record_stride)});
      // A streamed bank: a model buffer of no bytes, named by its id.
      SetWeightsFromUnownedBuffer(bank.Weights(),
                                  ::litert::BufferRef<uint8_t>());
      const int32_t model_buffer_id =
          static_cast<int32_t>(bank.Weights().GetBufferId());
      WindowedMoeStreamSourceEntry entry;
      entry.external_buffer_id = ops.external_buffer_id;
      entry.model_buffer_id = model_buffer_id;
      entry.length = layout.bank_bytes();
      entry.packing = kExpertRecordsPackingV1;
      EXPECT_EQ(stream_sources.count(model_buffer_id), 0u)
          << "the banks of two groups share a model buffer";
      stream_sources[model_buffer_id] = entry;

      auto& z = Tensor("z" + tag, f32, {1, 1, kHidden});
      WindowedMoeParams moe_params;
      moe_params.layout = layout;
      moe_params.window_size = kWindow;
      moe_params.rows = 1;
      auto& moe = sg->EmplaceOp();
      SetCustomOrComposite(moe, /*as_composite=*/false, kWindowedMoeOp,
                           SerializeWindowedMoe(moe_params));
      ::litert::internal::AttachInput(value, moe);
      ::litert::internal::AttachInput(&trace, moe);
      ::litert::internal::AttachInput(&weights, moe);
      ::litert::internal::AttachInput(&bank, moe);
      ::litert::internal::AttachOutput(&z, moe);
      groups.push_back(std::move(ops));
      x0 = &z;
    }
    for (LiteRtTensorT* state_out : states_out) {
      sg->Outputs().push_back(state_out);
    }
    sg->Outputs().push_back(x0);
  }

  litert::compiler::Subgraph SubgraphView() const {
    return litert::compiler::Subgraph(LrtGetCompilerContext(), sg);
  }
};

// How an engine is built: the GEMV groups, the decode engine's auxiliary
// streams, and the anchor's switch (nullptr: unset).
struct AnchorBuild {
  bool fuse_groups = true;
  bool default_aux_streams = true;
  const char* anchor = nullptr;
};

Expected<TensorRtBuildResult> BuildAnchorEngine(const AnchorTrunkGraph& graph,
                                                const AnchorBuild& build) {
  ScopedEnv groups_env(kFuseGemvGroupsVariable,
                       build.fuse_groups ? nullptr : "0");
  ScopedEnv aux_env(kDecodeAuxStreamsVariable,
                    build.default_aux_streams ? nullptr : "0");
  ScopedEnv anchor_env(kWindowedRouterAsapAnchorVariable, build.anchor);
  ScopedTensorRtWeightStreamSources scope(&graph.stream_sources);
  return BuildTensorRtEngine(graph.SubgraphView());
}

// The names of the layers of the enqueues it records, in the order TensorRT
// reports them.
class LayerOrderProfiler final : public nvinfer1::IProfiler {
 public:
  void reportLayerTime(const char* layer_name, float /*ms*/) noexcept override {
    if (recording) names.emplace_back(layer_name != nullptr ? layer_name : "");
  }
  bool recording = true;
  std::vector<std::string> names;
};

// What one engine is and does: its layers as the inspector lists them, the
// layers of its first enqueue in the order they are reported, and the bytes
// of its outputs after each step.
struct AnchorRun {
  bool complete = false;
  // The inspector's JSON, and the names it lists, in its order.
  std::string layers_json;
  std::vector<std::string> inspected;
  std::vector<std::string> profiled;
  int32_t num_layers = 0;
  int64_t device_bytes = 0;
  std::vector<int> in_place_state_inputs;
  // Per step: every window state, then z.
  std::vector<std::vector<uint8_t>> outputs;
};

// The quoted strings of `json`, in order and without repeats. With the
// profiling verbosity the builder leaves at its default, the inspector's JSON
// is {"Layers": ["<name>", ...]}: the engine's layer names in the engine's
// order (and "Layers").
std::vector<std::string> QuotedStrings(const std::string& json) {
  std::vector<std::string> strings;
  std::set<std::string> seen;
  for (size_t open = json.find('"'); open != std::string::npos;) {
    const size_t close = json.find('"', open + 1);
    if (close == std::string::npos) break;
    std::string quoted = json.substr(open + 1, close - open - 1);
    if (seen.insert(quoted).second) strings.push_back(std::move(quoted));
    open = json.find('"', close + 1);
  }
  return strings;
}

std::string Joined(const std::vector<std::string>& names) {
  std::string joined;
  for (const std::string& name : names) {
    if (!joined.empty()) joined += ", ";
    joined += name;
  }
  return joined;
}

bool StartsWith(const std::string& text, const char* prefix) {
  return text.compare(0, std::strlen(prefix), prefix) == 0;
}

// The number whose digits are at `*at` in `text`, with `*at` moved past
// them; -1 without a digit there.
long ReadNumber(const std::string& text, size_t* at) {
  const size_t begin = *at;
  while (*at < text.size() &&
         std::isdigit(static_cast<unsigned char>(text[*at]))) {
    ++*at;
  }
  if (*at == begin || *at - begin > 9) return -1;
  return std::atol(text.substr(begin, *at - begin).c_str());
}

// A layer by the name the builder gave it, which ends in the builder's
// number for it. TensorRT lists a plugin layer under that name with a suffix
// of its own ("windowed_moe_trt_30_myl0_8").
struct BuilderLayer {
  long number = -1;
  std::string name;
};

// Whether `engine_name` starts with `prefix` and a number.
bool IsNumberedLayer(const std::string& engine_name, const char* prefix,
                     BuilderLayer* layer) {
  if (!StartsWith(engine_name, prefix)) return false;
  size_t at = std::strlen(prefix);
  const long number = ReadNumber(engine_name, &at);
  if (number < 0) return false;
  layer->number = number;
  layer->name = engine_name.substr(0, at);
  return true;
}

// Whether `engine_name` is the GEMV plugin layer of one FULLY_CONNECTED op,
// "cuda_subbyte_gemv_<weights tensor>_trt_<number>...": not a group's.
bool IsSingleGemvLayer(const std::string& engine_name, BuilderLayer* layer) {
  if (!StartsWith(engine_name, kGemvLayerPrefix)) return false;
  size_t at = std::strlen(kGemvLayerPrefix);
  if (ReadNumber(engine_name, &at) < 0) return false;
  if (engine_name.compare(at, std::strlen(kBuilderNumberPrefix),
                          kBuilderNumberPrefix) != 0) {
    return false;
  }
  at += std::strlen(kBuilderNumberPrefix);
  const long number = ReadNumber(engine_name, &at);
  if (number < 0) return false;
  layer->number = number;
  layer->name = engine_name.substr(0, at);
  return true;
}

// Whether `engine_name` is a layer of an anchor: its select under the name
// the builder gave it, or the node TensorRT fuses the anchor's layers into.
// The graphs here have no other select.
bool IsAnchorLayer(const std::string& engine_name) {
  return StartsWith(engine_name, kAnchorSelectLayerPrefix) ||
         (StartsWith(engine_name, kFusedLayerPrefix) &&
          engine_name.find(kFusedSelectPart) != std::string::npos);
}

// Where the layer the builder named `name` stands in `order`; -1 if it does
// not.
long PositionOf(const std::vector<std::string>& order,
                const std::string& name) {
  for (size_t i = 0; i < order.size(); ++i) {
    const std::string& entry = order[i];
    if (entry.compare(0, name.size(), name) == 0 &&
        (entry.size() == name.size() ||
         !std::isdigit(static_cast<unsigned char>(entry[name.size()])))) {
      return static_cast<long>(i);
    }
  }
  return -1;
}

// Where the anchors' layers stand in `order`.
std::vector<long> AnchorPositions(const std::vector<std::string>& order) {
  std::vector<long> positions;
  for (size_t i = 0; i < order.size(); ++i) {
    if (IsAnchorLayer(order[i])) positions.push_back(static_cast<long>(i));
  }
  return positions;
}

// Deserializes `built` with a streaming session of its own, and runs `steps`
// decode steps with a hidden state that changes with the step, so that the
// routers select other experts. The window states stay in their buffers from
// step to step, as dispatch keeps them.
void RunAnchorEngine(const AnchorTrunkGraph& graph,
                     const TensorRtBuildResult& built, int steps,
                     AnchorRun* run) {
  const int num_groups = static_cast<int>(graph.groups.size());
  ASSERT_FALSE(built.engine.empty());
  ASSERT_EQ(built.input_names.size(), static_cast<size_t>(1 + num_groups));
  ASSERT_EQ(built.output_names.size(), static_cast<size_t>(num_groups + 1));
  for (int g = 0; g < num_groups; ++g) {
    run->in_place_state_inputs.push_back(
        InPlaceStateInput(built.output_names[g]));
  }

  QuietLogger logger;
  constexpr uint64_t kSeed = 0x5eedULL;
  MoeStreamSessionConfig config;
  config.enable_calibration = false;
  config.io_threads = 2;
  auto session = Must(MoeStreamSession::Create(
      config,
      [kSeed](uint32_t id, const ExpertRecordLayout& layout,
              uint64_t /*bank_length*/, IoExecutor* executor)
          -> Expected<std::unique_ptr<ExpertRecordSource>> {
        return std::unique_ptr<ExpertRecordSource>(
            std::make_unique<FakeExpertRecordSource>(layout, kSeed + id,
                                                     executor));
      },
      CreateCudaMoeStreamDeviceBackend()));
  ASSERT_NE(session, nullptr);
  TrackingSessionBinder binder(session);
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
        runtime->deserializeCudaEngine(built.engine.data(),
                                       built.engine.size()));
    ASSERT_NE(engine, nullptr);
    run->num_layers = engine->getNbLayers();
    run->device_bytes = engine->getDeviceMemorySizeV2();
    {
      std::unique_ptr<nvinfer1::IEngineInspector> inspector(
          engine->createEngineInspector());
      ASSERT_NE(inspector, nullptr);
      const char* information = inspector->getEngineInformation(
          nvinfer1::LayerInformationFormat::kJSON);
      ASSERT_NE(information, nullptr);
      run->layers_json = information;
      run->inspected = QuotedStrings(run->layers_json);
    }
    LayerOrderProfiler profiler;
    std::unique_ptr<nvinfer1::IExecutionContext> context(
        engine->createExecutionContext());
    ASSERT_NE(context, nullptr);
    context->setProfiler(&profiler);

    StreamGuard stream;
    DeviceBuffer<float> d_hidden(AnchorTrunkGraph::kHidden);
    DeviceBuffer<float> d_z(AnchorTrunkGraph::kHidden);
    std::vector<std::unique_ptr<DeviceBuffer<int32_t>>> d_states;
    const std::vector<int32_t> initial_state(AnchorTrunkGraph::kWindow + 1, 0);
    ASSERT_TRUE(context->setTensorAddress(built.input_names[0].c_str(),
                                          d_hidden.data()));
    for (int g = 0; g < num_groups; ++g) {
      d_states.push_back(std::make_unique<DeviceBuffer<int32_t>>(
          AnchorTrunkGraph::kWindow + 1));
      d_states.back()->CopyFromHost(initial_state.data(), initial_state.size(),
                                    stream.stream);
      // The state in and out in one buffer.
      ASSERT_TRUE(context->setTensorAddress(built.input_names[1 + g].c_str(),
                                            d_states.back()->data()));
      ASSERT_TRUE(context->setTensorAddress(built.output_names[g].c_str(),
                                            d_states.back()->data()));
    }
    ASSERT_TRUE(context->setTensorAddress(
        built.output_names[num_groups].c_str(), d_z.data()));

    for (int step = 0; step < steps; ++step) {
      std::vector<float> hidden(AnchorTrunkGraph::kHidden);
      for (int i = 0; i < AnchorTrunkGraph::kHidden; ++i) {
        hidden[i] = 0.75f * std::sin(0.37f * static_cast<float>(i + 1) *
                                     static_cast<float>(step + 1));
      }
      d_hidden.CopyFromHost(hidden.data(), hidden.size(), stream.stream);
      ASSERT_TRUE(context->enqueueV3(stream.stream)) << "step " << step;
      std::vector<uint8_t> bytes(num_groups * initial_state.size() *
                                     sizeof(int32_t) +
                                 AnchorTrunkGraph::kHidden * sizeof(float));
      uint8_t* at = bytes.data();
      for (int g = 0; g < num_groups; ++g) {
        d_states[g]->CopyToHost(reinterpret_cast<int32_t*>(at),
                                initial_state.size(), stream.stream);
        at += initial_state.size() * sizeof(int32_t);
      }
      d_z.CopyToHost(reinterpret_cast<float*>(at), AnchorTrunkGraph::kHidden,
                     stream.stream);
      ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);
      run->outputs.push_back(std::move(bytes));
      // One enqueue's layers. (The profiler stays set: a context takes no
      // null profiler, and is destroyed before this one.)
      profiler.recording = false;
    }
    run->profiled = profiler.names;
  }
  EXPECT_TRUE(session->CheckStatus().HasValue());
  session->Stop();
  run->complete = true;
}

// The layers of one group, by the names the builder gave them: its router,
// its MoE layer, and the GEMV layers of its trunk ops that are layers of
// their own (every one but the op a GEMV group holds with the router's
// projection).
struct AnchorGroupLayers {
  std::string router;
  std::string moe;
  std::vector<std::string> trunk;
};

// The groups among the engine's layer `names`, in the order the builder
// lowered them. The builder lowers a group's router, then its trunk, then its
// MoE layer, so the trunk's GEMV layers are those it numbered between the
// two: whatever precedes the router (the projections to x0 and to the router
// logits) and whatever follows the MoE layer has a number outside. Where the
// engine puts any of them plays no part.
void FindAnchorGroupLayers(const std::vector<std::string>& names,
                           size_t num_groups, bool fuse_groups,
                           std::vector<AnchorGroupLayers>* groups) {
  SCOPED_TRACE("layers: " + Joined(names));
  std::map<long, std::string> routers;
  std::map<long, std::string> moes;
  std::map<long, std::string> gemvs;
  bool has_gemv_group = false;
  for (const std::string& name : names) {
    BuilderLayer layer;
    if (IsNumberedLayer(name, kRouterLayerPrefix, &layer)) {
      routers[layer.number] = layer.name;
    } else if (IsNumberedLayer(name, kMoeLayerPrefix, &layer)) {
      moes[layer.number] = layer.name;
    } else if (IsSingleGemvLayer(name, &layer)) {
      gemvs[layer.number] = layer.name;
    } else if (StartsWith(name, kGemvGroupLayerPrefix)) {
      has_gemv_group = true;
    }
  }
  ASSERT_EQ(routers.size(), num_groups);
  ASSERT_EQ(moes.size(), num_groups);
  // The router's projection and the first trunk op as one group plugin, or as
  // two layers.
  EXPECT_EQ(has_gemv_group, fuse_groups);
  const size_t trunk_layers =
      AnchorTrunkGraph::kTrunkOps - (fuse_groups ? 1 : 0);
  auto router = routers.begin();
  auto moe = moes.begin();
  long previous_moe = -1;
  for (size_t g = 0; g < num_groups; ++g, ++router, ++moe) {
    ASSERT_LT(previous_moe, router->first) << "group " << g;
    ASSERT_LT(router->first, moe->first) << "group " << g;
    AnchorGroupLayers group;
    group.router = router->second;
    group.moe = moe->second;
    for (const auto& [number, name] : gemvs) {
      if (number > router->first && number < moe->first) {
        group.trunk.push_back(name);
      }
    }
    ASSERT_EQ(group.trunk.size(), trunk_layers) << "group " << g;
    groups->push_back(std::move(group));
    previous_moe = moe->first;
  }
}

// In `order`: each router before every trunk layer of its group, and those
// before the group's MoE layer; and one anchor layer per group, after the
// group's router and before its trunk.
void ExpectRoutersAnchoredBeforeTheirTrunks(
    const std::vector<AnchorGroupLayers>& groups,
    const std::vector<std::string>& order, const std::string& what) {
  SCOPED_TRACE(what + ": " + Joined(order));
  const std::vector<long> anchors = AnchorPositions(order);
  ASSERT_EQ(anchors.size(), groups.size());
  for (size_t g = 0; g < groups.size(); ++g) {
    SCOPED_TRACE("group " + std::to_string(g));
    const long router = PositionOf(order, groups[g].router);
    const long moe = PositionOf(order, groups[g].moe);
    ASSERT_GE(router, 0) << groups[g].router;
    ASSERT_GE(moe, 0) << groups[g].moe;
    // The groups' anchors in the groups' order: a group reads the output of
    // the MoE layer of the one before.
    const long anchor = anchors[g];
    EXPECT_LT(router, anchor);
    EXPECT_LT(anchor, moe);
    EXPECT_LT(router, moe);
    for (const std::string& name : groups[g].trunk) {
      const long trunk = PositionOf(order, name);
      ASSERT_GE(trunk, 0) << name;
      EXPECT_LT(router, trunk) << name;
      EXPECT_LT(anchor, trunk) << name;
      EXPECT_LT(trunk, moe) << name;
    }
  }
}

// Whether every router stands after every trunk layer of its group in
// `order`: where a scheduler puts a branch that nothing reads before the MoE
// layer.
bool RoutersSunk(const std::vector<AnchorGroupLayers>& groups,
                 const std::vector<std::string>& order) {
  if (groups.empty()) return false;
  for (const AnchorGroupLayers& group : groups) {
    const long router = PositionOf(order, group.router);
    if (router < 0) return false;
    for (const std::string& name : group.trunk) {
      const long trunk = PositionOf(order, name);
      if (trunk < 0 || router < trunk) return false;
    }
  }
  return true;
}

// What the engines of one graph, built with the anchor (`run_on`) and without
// (`run_off`), have to show. With it: one anchor layer per router, and every
// router before its anchor and that before the trunk of its group, in the
// order of the engine's layers and in the order one enqueue ran them. Without
// it: no anchor layer. The window states in place in both, and the same
// output bytes at every step.
void ExpectAnchorRuns(size_t num_groups, bool fuse_groups,
                      bool default_aux_streams, const AnchorRun& run_on,
                      const AnchorRun& run_off) {
  // The engine's layers by the names the profiler reports, which are layer
  // names only.
  ASSERT_FALSE(run_on.profiled.empty());
  ASSERT_FALSE(run_off.profiled.empty());
  std::vector<AnchorGroupLayers> groups_on;
  ASSERT_NO_FATAL_FAILURE(FindAnchorGroupLayers(run_on.profiled, num_groups,
                                                fuse_groups, &groups_on));
  ASSERT_NO_FATAL_FAILURE(ExpectRoutersAnchoredBeforeTheirTrunks(
      groups_on, run_on.inspected, "anchor on, inspector order"));
  ASSERT_NO_FATAL_FAILURE(ExpectRoutersAnchoredBeforeTheirTrunks(
      groups_on, run_on.profiled, "anchor on, profiler order"));
  const size_t anchor_layers = AnchorPositions(run_on.inspected).size();

  // Without the anchor: none of its layers, under their own names or fused,
  // and one layer less per router. Where the routers stand is reported.
  EXPECT_TRUE(AnchorPositions(run_off.inspected).empty())
      << Joined(run_off.inspected);
  EXPECT_TRUE(AnchorPositions(run_off.profiled).empty())
      << Joined(run_off.profiled);
  EXPECT_EQ(run_off.layers_json.find(kAnchorLayerName), std::string::npos)
      << run_off.layers_json;
  EXPECT_EQ(run_on.num_layers - run_off.num_layers,
            static_cast<int32_t>(num_groups));
  std::vector<AnchorGroupLayers> groups_off;
  ASSERT_NO_FATAL_FAILURE(FindAnchorGroupLayers(run_off.profiled, num_groups,
                                                fuse_groups, &groups_off));
  const bool off_router_sunk = RoutersSunk(groups_off, run_off.inspected);
  const bool off_router_sunk_profiled =
      RoutersSunk(groups_off, run_off.profiled);

  // The window states stay in place of their inputs.
  ASSERT_EQ(run_on.in_place_state_inputs.size(), num_groups);
  ASSERT_EQ(run_off.in_place_state_inputs.size(), num_groups);
  for (size_t g = 0; g < num_groups; ++g) {
    EXPECT_EQ(run_on.in_place_state_inputs[g], static_cast<int>(1 + g));
    EXPECT_EQ(run_off.in_place_state_inputs[g], static_cast<int>(1 + g));
  }

  // The same bits at every step.
  ASSERT_FALSE(run_on.outputs.empty());
  ASSERT_EQ(run_on.outputs.size(), run_off.outputs.size());
  bool bit_identical = true;
  std::set<std::vector<uint8_t>> distinct_outputs;
  for (size_t step = 0; step < run_on.outputs.size(); ++step) {
    ASSERT_EQ(run_on.outputs[step].size(), run_off.outputs[step].size());
    const bool same =
        std::memcmp(run_on.outputs[step].data(), run_off.outputs[step].data(),
                    run_on.outputs[step].size()) == 0;
    EXPECT_TRUE(same) << "step " << step;
    bit_identical = bit_identical && same;
    distinct_outputs.insert(run_on.outputs[step]);
  }
  // The steps differ: the comparison is not of one result eight times.
  EXPECT_GT(distinct_outputs.size(), 1u);

  std::printf(
      "[ASAP_ANCHOR] groups=%d aux=%s off_router_sunk=%d layers_on=%d "
      "layers_off=%d device_bytes_on=%lld device_bytes_off=%lld "
      "bit_identical=%d routers=%zu anchor_layers=%zu "
      "off_router_sunk_profiled=%d distinct_steps=%zu\n",
      fuse_groups ? 1 : 0, default_aux_streams ? "default" : "0",
      off_router_sunk ? 1 : 0, run_on.num_layers, run_off.num_layers,
      static_cast<long long>(run_on.device_bytes),
      static_cast<long long>(run_off.device_bytes), bit_identical ? 1 : 0,
      num_groups, anchor_layers, off_router_sunk_profiled ? 1 : 0,
      distinct_outputs.size());
}

// Builds `graph` with the anchor (`on`: the switch's value, nullptr for
// unset) and without (=0), runs both for eight steps, and checks them
// (ExpectAnchorRuns).
void ExpectAnchorOrdersRouters(const AnchorTrunkGraph& graph, bool fuse_groups,
                               bool default_aux_streams,
                               const char* on = nullptr) {
  constexpr int kSteps = 8;
  SCOPED_TRACE(std::string("groups=") + (fuse_groups ? "1" : "0") +
               " aux=" + (default_aux_streams ? "default" : "0"));
  AnchorBuild build;
  build.fuse_groups = fuse_groups;
  build.default_aux_streams = default_aux_streams;

  build.anchor = on;
  auto built_on = BuildAnchorEngine(graph, build);
  ASSERT_TRUE(built_on.HasValue()) << built_on.Error().Message();
  AnchorRun run_on;
  RunAnchorEngine(graph, *built_on, kSteps, &run_on);
  ASSERT_TRUE(run_on.complete);

  build.anchor = "0";
  auto built_off = BuildAnchorEngine(graph, build);
  ASSERT_TRUE(built_off.HasValue()) << built_off.Error().Message();
  AnchorRun run_off;
  RunAnchorEngine(graph, *built_off, kSteps, &run_off);
  ASSERT_TRUE(run_off.complete);

  ASSERT_EQ(run_on.outputs.size(), static_cast<size_t>(kSteps));
  ExpectAnchorRuns(graph.groups.size(), fuse_groups, default_aux_streams,
                   run_on, run_off);
}

TEST(WindowedMoeGraphTest, AsapAnchorOrdersRouterBeforeTrunk) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";
  EnsureWindowedMoePluginsRegistered();
  for (const bool fuse_groups : {true, false}) {
    for (const bool default_aux_streams : {true, false}) {
      AnchorTrunkGraph graph;
      graph.Build(/*with_pre=*/true, /*num_groups=*/1);
      ExpectAnchorOrdersRouters(graph, fuse_groups, default_aux_streams);
      if (::testing::Test::HasFatalFailure()) return;
    }
  }
}

// The first group of a partition: the router's branch forks from the
// partition's input.
TEST(WindowedMoeGraphTest, AsapAnchorNetworkInputSource) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";
  EnsureWindowedMoePluginsRegistered();
  for (const bool fuse_groups : {true, false}) {
    for (const bool default_aux_streams : {true, false}) {
      AnchorTrunkGraph graph;
      graph.Build(/*with_pre=*/false, /*num_groups=*/1);
      ExpectAnchorOrdersRouters(graph, fuse_groups, default_aux_streams);
      if (::testing::Test::HasFatalFailure()) return;
    }
  }
}

// Two routers and two MoE layers over distinct banks: an anchor each.
TEST(WindowedMoeGraphTest, AsapAnchorTwoGroups) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";
  EnsureWindowedMoePluginsRegistered();
  for (const bool default_aux_streams : {true, false}) {
    AnchorTrunkGraph graph;
    graph.Build(/*with_pre=*/true, /*num_groups=*/2);
    ASSERT_EQ(graph.groups.size(), 2u);
    ASSERT_NE(graph.groups[0].external_buffer_id,
              graph.groups[1].external_buffer_id);
    ASSERT_EQ(graph.stream_sources.size(), 2u);
    ExpectAnchorOrdersRouters(graph, /*fuse_groups=*/true, default_aux_streams);
    if (::testing::Test::HasFatalFailure()) return;
  }
}

// Only "0" turns the anchor off.
TEST(WindowedMoeGraphTest, AsapAnchorSwitch) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";
  EnsureWindowedMoePluginsRegistered();
  for (const char* on : {"1", "yes"}) {
    SCOPED_TRACE(std::string("switch='") + on + "'");
    AnchorTrunkGraph graph;
    graph.Build(/*with_pre=*/true, /*num_groups=*/1);
    // Against the engine of "0", as for the unset switch.
    ExpectAnchorOrdersRouters(graph, /*fuse_groups=*/true,
                              /*default_aux_streams=*/false, on);
    if (::testing::Test::HasFatalFailure()) return;
  }
}

// A router with no trunk layer between it and its MoE layer (the logits and
// the MoE's input are the partition's inputs) gets no anchor.
TEST(WindowedMoeGraphTest, AsapAnchorSkipsAdjacentRouter) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";
  EnsureWindowedMoePluginsRegistered();
  QuietLogger logger;
  PairedWindowedGraph g;
  g.Build(/*as_composite=*/false, /*register_stream_source=*/true);
  TensorRtBuildResult built;
  {
    ScopedEnv anchor_env(kWindowedRouterAsapAnchorVariable, nullptr);
    ScopedTensorRtWeightStreamSources scope(&g.stream_sources);
    built = Must(BuildTensorRtEngine(g.SubgraphView()));
  }
  ASSERT_FALSE(built.engine.empty());

  MoeStreamSessionConfig config;
  config.enable_calibration = false;
  config.io_threads = 2;
  auto session = Must(MoeStreamSession::Create(
      config,
      [](uint32_t /*id*/, const ExpertRecordLayout& layout,
         uint64_t /*bank_length*/, IoExecutor* executor)
          -> Expected<std::unique_ptr<ExpertRecordSource>> {
        return std::unique_ptr<ExpertRecordSource>(
            std::make_unique<FakeExpertRecordSource>(layout, /*seed=*/5,
                                                     executor));
      },
      CreateCudaMoeStreamDeviceBackend()));
  ASSERT_NE(session, nullptr);
  TrackingSessionBinder binder(session);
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
        runtime->deserializeCudaEngine(built.engine.data(),
                                       built.engine.size()));
    ASSERT_NE(engine, nullptr);
    std::unique_ptr<nvinfer1::IEngineInspector> inspector(
        engine->createEngineInspector());
    ASSERT_NE(inspector, nullptr);
    const char* information = inspector->getEngineInformation(
        nvinfer1::LayerInformationFormat::kJSON);
    ASSERT_NE(information, nullptr);
    const std::string layers = information;
    EXPECT_NE(layers.find(kRouterLayerPrefix), std::string::npos) << layers;
    EXPECT_NE(layers.find(kMoeLayerPrefix), std::string::npos) << layers;
    // No layer of an anchor, under its own name or fused.
    EXPECT_EQ(layers.find(kAnchorLayerName), std::string::npos) << layers;
    EXPECT_TRUE(AnchorPositions(QuotedStrings(layers)).empty()) << layers;
  }
  session->Stop();
}

}  // namespace
}  // namespace litert::nvidia
