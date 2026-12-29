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

#include "litert/vendors/nvidia/compiler/lut_moe_plugin.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/compiler/lut_moe_plugin_fields.h"
#include "litert/vendors/nvidia/compiler/tensorrt_rtx_plugin_compat.h"
#include "NvInfer.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/lut_linear_formats.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_class_lru.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_kernels.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_layout.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_test_service.h"

namespace litert::nvidia {
namespace {

using nvinfer1::DataType;
using nvinfer1::Dims2;
using nvinfer1::ITensor;
using Plugin = std::unique_ptr<nvinfer1::IPluginV3>;
using tensorrt_rtx_1_5_0_99::AddPluginV3;

constexpr int kExperts = 4;
constexpr int kDim = 64;
constexpr int kTopK = 2;
constexpr int kSlots = 64;
constexpr int kStride = 8192;
constexpr LutMoeLayout kLayout{kStride, 0, 4096, 2048, 4224};
constexpr LutMoeCacheSpec kSpec{/*external_buffer_id=*/3, kExperts, kTopK,
                                kDim, kDim, /*code_format=*/1,
                                /*scale_format=*/2, /*block=*/32,
                                /*activation_fn=*/2, /*activation_type=*/0,
                                /*output_type=*/0, /*activation_limit=*/16};

class Logger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kERROR) std::fprintf(stderr, "%s\n", message);
  }
};

struct Buffer {
  void* ptr = nullptr;
  ~Buffer() {
    if (ptr) cudaFree(ptr);
  }
  void Allocate(size_t bytes, const void* src = nullptr) {
    ASSERT_EQ(cudaMalloc(&ptr, bytes), cudaSuccess);
    if (src) {
      ASSERT_EQ(cudaMemcpy(ptr, src, bytes, cudaMemcpyHostToDevice), cudaSuccess);
    } else {
      ASSERT_EQ(cudaMemset(ptr, 0xff, bytes), cudaSuccess);
    }
  }
};

// A minimal session. Cache-mode copies read mapped records directly, unless
// the binding has inline fills off: then their misses ring this host too.
// Prefill requests are served on a separate stream, including reuse of the
// same slots by a later wave. No filesystem, model runtime or dispatch
// dependencies.
class TestBinder final : public LutMoeCacheBinder {
 public:
  ~TestBinder() override {
    if (fork_.plan_ready) cudaEventDestroy(fork_.plan_ready);
    if (fork_.fills_done) cudaEventDestroy(fork_.fills_done);
    if (fork_.fill_stream) cudaStreamDestroy(fork_.fill_stream);
    if (mail_) cudaFreeHost(mail_);
    if (bank_) cudaFreeHost(bank_);
  }

  std::shared_ptr<void> Bind(const LutMoeCacheSpec& s,
                             const LutMoeCacheBinding** binding,
                             std::string* error) noexcept override {
    if (s.external_buffer_id != kSpec.external_buffer_id ||
        s.activation_limit != kSpec.activation_limit || s.experts != kExperts) {
      *error = "Unexpected cache metadata";
      return nullptr;
    }
    *binding = binding_.get();
    ++calls;
    return binding_;
  }

  // The pool's own inline limit stays at the library default (8) either way:
  // without inline fills, the plugin must not depend on a zero limit.
  void Init(const uint8_t* records, bool inline_fills = true) {
    binding_->inline_fills = inline_fills;
    using moe_cache::InitDecay;
    using moe_cache::kDecaySize;
    using moe_cache::Mailbox;
    using moe_cache::MakeView;
    using moe_cache::StorageBytes;
    using moe_cache::View;
    ASSERT_EQ(cudaStreamCreateWithFlags(&fork_.fill_stream, cudaStreamNonBlocking),
              cudaSuccess);
    ASSERT_EQ(cudaEventCreateWithFlags(&fork_.plan_ready, cudaEventDisableTiming),
              cudaSuccess);
    ASSERT_EQ(cudaEventCreateWithFlags(&fork_.fills_done, cudaEventDisableTiming),
              cudaSuccess);
    ASSERT_EQ(cudaHostAlloc(reinterpret_cast<void**>(&mail_), sizeof(Mailbox),
                            cudaHostAllocMapped), cudaSuccess);
    new (mail_) Mailbox{};
    Mailbox* mapped_mail = nullptr;
    ASSERT_EQ(cudaHostGetDevicePointer(reinterpret_cast<void**>(&mapped_mail),
                                       mail_, 0), cudaSuccess);
    ASSERT_EQ(cudaHostAlloc(reinterpret_cast<void**>(&bank_), kExperts * kStride,
                            cudaHostAllocMapped), cudaSuccess);
    std::memcpy(bank_, records, kExperts * kStride);
    uint8_t* mapped = nullptr;
    ASSERT_EQ(cudaHostGetDevicePointer(reinterpret_cast<void**>(&mapped), bank_, 0),
              cudaSuccess);
    float table[kDecaySize];
    InitDecay(table);
    ASSERT_NO_FATAL_FAILURE(decay_.Allocate(sizeof(table), table));
    ASSERT_NO_FATAL_FAILURE(arena_.Allocate(kSlots * kStride));
    ASSERT_NO_FATAL_FAILURE(metadata_.Allocate(StorageBytes(1, kExperts, kSlots, 2)));
    binding_->layout = kLayout;
    binding_->fork = &fork_;
    binding_->cache = MakeView(metadata_.ptr, 1, kExperts, kSlots, 2, kStride,
                               static_cast<float*>(decay_.ptr), mapped_mail);
    const View v = binding_->cache;
    ASSERT_EQ(LaunchInit(v, nullptr), cudaSuccess);
    ASSERT_EQ(LaunchSetRegions(v, static_cast<uint8_t*>(arena_.ptr), kSlots,
                               nullptr, 0, false, nullptr), cudaSuccess);
    for (int k = 0; k < kExperts; ++k) {
      ASSERT_EQ(LaunchPublishHost(v, k, mapped + k * kStride, nullptr),
                cudaSuccess);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  }

  // All records are pinned, so the transfer worker can consume the mailbox
  // directly. The enqueue thread may still be inside TensorRT when the first
  // wave posts; it cannot also be responsible for completing that request.
  // Every request has `fills` records: a bank wave, or the misses of a plan.
  void Serve(const std::atomic<bool>& stop, uint32_t fills) {
    uint32_t served = 0;
    while (!stop.load(std::memory_order_acquire)) {
      const uint32_t request = std::atomic_ref<uint32_t>(mail_->request_seq)
                                   .load(std::memory_order_acquire);
      if (request == served) continue;
      ASSERT_EQ(request, served + 1);
      const uint32_t count = mail_->count;
      ASSERT_EQ(count, fills);
      for (uint32_t i = 0; i < count; ++i) {
        const auto f = mail_->fills[i];
        ASSERT_GE(f.key, 0);
        ASSERT_LT(f.key, kExperts);
        ASSERT_GE(f.slot, 0);
        ASSERT_LT(f.slot, kSlots);
        auto* dst = static_cast<uint8_t*>(arena_.ptr) + f.slot * kStride;
        ASSERT_EQ(cudaMemcpyAsync(dst, bank_ + f.key * kStride, kStride,
                                  cudaMemcpyHostToDevice, fork_.fill_stream),
                  cudaSuccess);
        ASSERT_EQ(moe_cache::LaunchPublish(binding_->cache, f, fork_.fill_stream),
                  cudaSuccess);
      }
      served = request;
      std::atomic_ref<uint32_t>(mail_->served_seq).store(
          served, std::memory_order_release);
    }
  }

  // `misses`: the distinct experts of the first (cold) cache-mode plan. A
  // cold batch misses all four experts, more than its bank of two slots: it
  // takes them one at a time, in four waves.
  void Check(int rows, int misses) const {
    const bool inline_fills = binding_->inline_fills;
    EXPECT_EQ(mail_->device_status, 0);
    EXPECT_EQ(mail_->request_seq, rows > 8 ? 4 : inline_fills ? 0 : 1);
    EXPECT_EQ(mail_->served_seq, mail_->request_seq);
    moe_cache::Control control{};
    ASSERT_EQ(cudaMemcpy(&control, binding_->cache.control, sizeof(control),
                         cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(control.inline_fill_max, 8);
    EXPECT_EQ(control.inline_fills, rows > 8 || !inline_fills ? 0 : misses);
    EXPECT_EQ(control.doorbells, mail_->request_seq);
    EXPECT_EQ(control.bank_fills, rows > 8 ? kExperts : 0);
    EXPECT_EQ(control.bank_hits, 0);
  }
  moe_cache::Mailbox* mailbox() const { return mail_; }
  std::atomic<int> calls{0};

 private:
  std::shared_ptr<LutMoeCacheBinding> binding_ =
      std::make_shared<LutMoeCacheBinding>();
  LutMoeCacheFork fork_;
  moe_cache::Mailbox* mail_ = nullptr;
  uint8_t* bank_ = nullptr;
  Buffer metadata_, arena_, decay_;
};

Plugin Resident(float limit) {
  const auto tables = lut::MakeLutTables(lut::LutCodeFormat::kE2m1,
                                         lut::LutScaleFormat::kUe8m0);
  return Plugin(CreateLutMoePlugin(kExperts, kTopK, kDim, kDim, 4, 32, 2, 0, 0,
                                   kLayout, tables, 0, 16, limit));
}

// Build the two equivalent branches into the same serialized engine, then
// bind only at deserialization. This tests TensorRT's real creator lookup,
// shape negotiation, workspace sizes, scheduling and execution.
void CompareBranches(int rows, bool inline_fills = true) {
  Logger logger;
  std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(logger));
  ASSERT_NE(builder, nullptr);
  std::unique_ptr<nvinfer1::INetworkDefinition> net(builder->createNetworkV2(0));
  ASSERT_NE(net, nullptr);
  ITensor* x = net->addInput("x", DataType::kFLOAT, Dims2{rows, kDim});
  ITensor* ids = net->addInput("ids", DataType::kINT32, Dims2{rows, kTopK});
  ITensor* weights = net->addInput("weights", DataType::kFLOAT, Dims2{rows, kTopK});
  ITensor* token = net->addInput("token", DataType::kINT32, {1, {1}});
  constexpr int kHolderSize = kExperts * kStride + 16;
  ITensor* bank = net->addInput("bank", DataType::kINT64, {1, {kHolderSize / 8}});
  ITensor* scales = net->addInput("scales", DataType::kFLOAT, Dims2{2, kExperts});
  ASSERT_TRUE(x && ids && weights && token && bank && scales);
  auto resident = Resident(kSpec.activation_limit);
  Plugin prefetch(CreateLutMoePrefetchPlugin(kSpec));
  Plugin stream(CreateLutMoeStreamPlugin(kSpec));
  ASSERT_TRUE(resident && prefetch && stream);
  ITensor* resident_in[] = {x, ids, weights, bank, scales};
  ITensor* prefetch_in[] = {ids, token};
  auto* r = AddPluginV3(*net, resident_in, 5, *resident);
  auto* p = AddPluginV3(*net, prefetch_in, 2, *prefetch);
  ASSERT_TRUE(r && p);
  ITensor* stream_in[] = {x, ids, weights, p->getOutput(0)};
  auto* s = AddPluginV3(*net, stream_in, 4, *stream);
  ASSERT_NE(s, nullptr);
  r->getOutput(0)->setName("resident");
  net->markOutput(*r->getOutput(0));
  s->getOutput(0)->setName("streamed");
  net->markOutput(*s->getOutput(0));
  std::unique_ptr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());
  ASSERT_NE(config, nullptr);
  std::unique_ptr<nvinfer1::IHostMemory> bytes(
      builder->buildSerializedNetwork(*net, *config));
  ASSERT_NE(bytes, nullptr);

  TestBinder binder;
  auto pc = NewLutMoePrefetchCreator(&binder);
  auto sc = NewLutMoeStreamCreator(&binder);
  std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  ASSERT_TRUE(runtime->getPluginRegistry().registerCreator(*pc, ""));
  ASSERT_TRUE(runtime->getPluginRegistry().registerCreator(*sc, ""));
  std::unique_ptr<nvinfer1::ICudaEngine> engine(
      runtime->deserializeCudaEngine(bytes->data(), bytes->size()));
  ASSERT_NE(engine, nullptr);
  std::unique_ptr<nvinfer1::IExecutionContext> context(engine->createExecutionContext());
  ASSERT_NE(context, nullptr);
  ASSERT_GE(binder.calls.load(), 2);

  std::vector<uint8_t> records(kHolderSize);
  for (int e = 0; e < kExperts; ++e) {
    uint8_t* rec = records.data() + e * kStride;
    std::fill_n(rec, 4096, 0x11 * (e + 1));
    std::fill_n(rec + 4096, 256, 122 + e);
  }
  ASSERT_NO_FATAL_FAILURE(binder.Init(records.data(), inline_fills));
  std::vector<float> input(rows * kDim, 0.125f);
  std::vector<int32_t> route(rows * kTopK);
  for (size_t i = 0; i < route.size(); ++i) route[i] = i % kExperts;
  std::vector<float> w(route.size(), 0.5f), scale(2 * kExperts, 1);
  int32_t zero = 0;
  Buffer dx, di, dw, dt, db, ds, dr, dy;
  ASSERT_NO_FATAL_FAILURE(dx.Allocate(input.size() * 4, input.data()));
  ASSERT_NO_FATAL_FAILURE(di.Allocate(route.size() * 4, route.data()));
  ASSERT_NO_FATAL_FAILURE(dw.Allocate(w.size() * 4, w.data()));
  ASSERT_NO_FATAL_FAILURE(dt.Allocate(sizeof(zero), &zero));
  ASSERT_NO_FATAL_FAILURE(db.Allocate(records.size(), records.data()));
  ASSERT_NO_FATAL_FAILURE(ds.Allocate(scale.size() * 4, scale.data()));
  ASSERT_NO_FATAL_FAILURE(dr.Allocate(input.size() * 4));
  ASSERT_NO_FATAL_FAILURE(dy.Allocate(input.size() * 4));
  ASSERT_TRUE(context->setTensorAddress("x", dx.ptr));
  ASSERT_TRUE(context->setTensorAddress("ids", di.ptr));
  ASSERT_TRUE(context->setTensorAddress("weights", dw.ptr));
  ASSERT_TRUE(context->setTensorAddress("token", dt.ptr));
  ASSERT_TRUE(context->setTensorAddress("bank", db.ptr));
  ASSERT_TRUE(context->setTensorAddress("scales", ds.ptr));
  ASSERT_TRUE(context->setTensorAddress("resident", dr.ptr));
  ASSERT_TRUE(context->setTensorAddress("streamed", dy.ptr));
  cudaStream_t main;
  ASSERT_EQ(cudaStreamCreate(&main), cudaSuccess);
  // A cold cache-mode plan misses every distinct expert of its route. A
  // prefill batch asks for one record at a time: half of its bank of two.
  const int misses = std::min(rows * kTopK, kExperts);
  std::unique_ptr<moe_cache::TestService> service;
  if (rows > 8 || !inline_fills) {
    int device;
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    const uint32_t fills = rows > 8 ? 1 : misses;
    service = std::make_unique<moe_cache::TestService>(
        binder.mailbox(), device,
        [&binder, fills](const std::atomic<bool>& stop) {
          binder.Serve(stop, fills);
        });
    ASSERT_EQ(service->status(), cudaSuccess);
  }
  const bool launched = context->enqueueV3(main);
  const auto status = cudaStreamSynchronize(main);
  service.reset();
  EXPECT_EQ(cudaStreamDestroy(main), cudaSuccess);
  ASSERT_TRUE(launched);
  ASSERT_EQ(status, cudaSuccess);
  ASSERT_NO_FATAL_FAILURE(binder.Check(rows, misses));
  std::vector<float> reference(input.size()), result(input.size());
  ASSERT_EQ(cudaMemcpy(reference.data(), dr.ptr, input.size() * 4,
                       cudaMemcpyDeviceToHost), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(result.data(), dy.ptr, input.size() * 4,
                       cudaMemcpyDeviceToHost), cudaSuccess);
  ASSERT_GT(reference[0], 0);
  EXPECT_EQ(std::memcmp(result.data(), reference.data(), input.size() * 4), 0);
}

TEST(LutMoePluginTest, StreamedEngineIsBitIdenticalToResidentEngine) {
  for (int rows : {1, 8, 9, 64}) {
    SCOPED_TRACE(rows);
    ASSERT_NO_FATAL_FAILURE(CompareBranches(rows));
  }
}

// Without inline fills, prefetch launches no fill kernel and forks to no side
// stream: every miss of a decode plan is the host's, although each record is
// mapped and the pool's own limit would keep it on the device.
TEST(LutMoePluginTest, StreamedEngineWithoutInlineFillsIsBitIdentical) {
  for (int rows : {1, 2, 8, 9, 64}) {
    SCOPED_TRACE(rows);
    ASSERT_NO_FATAL_FAILURE(CompareBranches(rows, /*inline_fills=*/false));
  }
}

// Test both roles directly so a prefetch error cannot hide a stream error.
void CheckWithoutCache(nvinfer1::TensorRTPhase phase, TestBinder* binder,
                       bool expect_success) {
  auto spec = kSpec;
  lut_plugin::PackedFields<nvinfer1::PluginField> packed(spec);
  const nvinfer1::PluginFieldCollection fields{packed.count, packed.fields.data()};
  auto runtime = [](const Plugin& p) {
    return static_cast<nvinfer1::IPluginV3OneRuntime*>(
        p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  };
  for (bool prefetch : {true, false}) {
    SCOPED_TRACE(prefetch ? "prefetch" : "stream");
    auto creator = prefetch ? NewLutMoePrefetchCreator(binder)
                            : NewLutMoeStreamCreator(binder);
    Plugin plugin(creator->createPlugin("layer", &fields, phase));
    ASSERT_NE(plugin, nullptr);
    Plugin attached(runtime(plugin)->attachToContext(nullptr));
    ASSERT_NE(attached, nullptr);
    nvinfer1::PluginTensorDesc desc[4]{};
    if (prefetch) {
      desc[0].dims = Dims2{1, kTopK};
      desc[1].dims = {1, {1}};
      desc[0].type = desc[1].type = DataType::kINT32;
    } else {
      desc[0].dims = Dims2{1, kDim};
      desc[1].dims = desc[2].dims = Dims2{1, kTopK};
      desc[3].dims = Dims2{2, kExperts};
      desc[0].type = desc[2].type = DataType::kFLOAT;
      desc[1].type = desc[3].type = DataType::kINT32;
    }
    Buffer input, output, next, workspace;
    const size_t words = prefetch ? 2 * kExperts : kDim;
    ASSERT_NO_FATAL_FAILURE(input.Allocate(kDim * sizeof(float)));
    ASSERT_NO_FATAL_FAILURE(output.Allocate(words * sizeof(int32_t)));
    ASSERT_NO_FATAL_FAILURE(next.Allocate(sizeof(int32_t)));
    ASSERT_NO_FATAL_FAILURE(workspace.Allocate(4096));
    const void* inputs[] = {input.ptr, input.ptr, input.ptr, input.ptr};
    void* outputs[] = {output.ptr, next.ptr};
    const int result = runtime(attached)->enqueue(desc, nullptr, inputs, outputs,
                                                   workspace.ptr, nullptr);
    EXPECT_EQ(result == 0, expect_success);
    // Build profiling writes all zeros. Failure preserves the sentinel in
    // both the plan or activation and the output dependency token.
    std::vector<int32_t> got(words + 1);
    ASSERT_EQ(cudaMemcpy(got.data(), output.ptr, words * sizeof(int32_t),
                         cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(&got.back(), next.ptr, sizeof(int32_t),
                         cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(got, std::vector<int32_t>(words + 1, expect_success ? 0 : -1));
  }
}

TEST(LutMoePluginTest, BuildPhasePluginWritesZeros) {
  TestBinder binder;
  CheckWithoutCache(nvinfer1::TensorRTPhase::kBUILD, &binder, true);
  EXPECT_EQ(binder.calls.load(), 0);
}

TEST(LutMoePluginTest, UnboundRuntimePluginFailsEnqueue) {
  CheckWithoutCache(nvinfer1::TensorRTPhase::kRUNTIME, nullptr, false);
}

TEST(LutMoePluginTest, UninitializedCacheFailsEnqueue) {
  TestBinder binder;
  CheckWithoutCache(nvinfer1::TensorRTPhase::kRUNTIME, &binder, false);
  EXPECT_EQ(binder.calls.load(), 2);
}

TEST(LutMoePluginTest, ResidentPlanOfTheOldFieldSetStillLoads) {
  EnsureLutMoePluginRegistered();
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaLutMoe", "1", ""));
  ASSERT_NE(creator, nullptr);
  Plugin original = Resident(16);
  ASSERT_NE(original, nullptr);
  auto fields = [](nvinfer1::IPluginV3* p) {
    auto* capability = p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME);
    return static_cast<nvinfer1::IPluginV3OneRuntime*>(capability)->getFieldsToSerialize();
  };
  const auto* current = fields(original.get());
  ASSERT_EQ(current->nbFields, 15);
  ASSERT_STREQ(current->fields[14].name, "activation_limit");
  const nvinfer1::PluginFieldCollection old{14, current->fields};
  Plugin restored(creator->createPlugin("legacy", &old, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(restored, nullptr);
  const auto* round_trip = fields(restored.get());
  ASSERT_EQ(round_trip->nbFields, 15);
  float limit;
  std::memcpy(&limit, round_trip->fields[14].data, sizeof(limit));
  EXPECT_EQ(limit, 0.0f);
}

}  // namespace
}  // namespace litert::nvidia
