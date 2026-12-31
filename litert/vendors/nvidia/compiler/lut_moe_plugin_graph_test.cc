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

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/compiler/lut_moe_plugin.h"
#include "litert/vendors/nvidia/compiler/lut_moe_plugin_fields.h"
#include "litert/vendors/nvidia/compiler/lut_moe_plugin_op.h"
#include "litert/vendors/nvidia/compiler/lut_moe_plugin_test_graph.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "litert/vendors/nvidia/compiler/windowed_moe_op.h"
#include "litert/vendors/nvidia/compiler/windowed_router_anchor.h"
#include "NvInfer.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_gpu_test_util.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_kernels.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_layout.h"

namespace litert::nvidia::lut_ops::test {
namespace {

class Logger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kERROR) std::fprintf(stderr, "%s\n", message);
  }
};

class Binder final : public LutMoeCacheBinder {
 public:
  ~Binder() override {
    server_.reset();  // It reads the pinned bank.
    if (pinned_) cudaFreeHost(pinned_);
  }

  std::shared_ptr<void> Bind(const LutMoeCacheSpec& spec,
                             const LutMoeCacheBinding** out,
                             std::string* error) noexcept override {
    if (spec.external_buffer_id != Graph::kBuffer ||
        spec.experts != Graph::kExperts || spec.activation_limit != 16) {
      *error = "Unexpected graph binding";
      return nullptr;
    }
    *out = binding_.get();
    return binding_;
  }

  // With inline fills off, a host serves the misses, as a session would.
  void Init(const Graph& g, bool inline_fills) {
    const auto& l = g.layout;
    ASSERT_NO_FATAL_FAILURE(cache_.Create(Graph::kExperts, Graph::kExperts,
                                          Graph::kTopK, l.record_stride));
    ASSERT_EQ(cudaHostAlloc(&pinned_, g.bank.size(), cudaHostAllocMapped),
              cudaSuccess);
    std::memcpy(pinned_, g.bank.data(), g.bank.size());
    uint8_t* mapped = nullptr;
    ASSERT_EQ(cudaHostGetDevicePointer(reinterpret_cast<void**>(&mapped),
                                       pinned_, 0), cudaSuccess);
    binding_->layout = {l.record_stride, l.up_codes_offset, l.up_scales_offset,
                        l.down_codes_offset, l.down_scales_offset};
    binding_->cache = cache_.gpu;
    binding_->inline_fills = inline_fills;
    for (int e = 0; e < Graph::kExperts; ++e) {
      ASSERT_EQ(moe_cache::LaunchPublishHost(cache_.gpu, e,
                                            mapped + l.record_offset(e), nullptr),
                cudaSuccess);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    if (inline_fills) return;
    int device = 0;
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    const auto* bank = static_cast<const uint8_t*>(pinned_);
    server_ = std::make_unique<moe_cache::test::HostFillServer>(
        cache_.gpu, cache_.mail, cache_.arena.data, device,
        [bank, l](int key) { return bank + l.record_offset(key); });
  }

  // After the stream that ran the engine is idle.
  void Check() {
    EXPECT_EQ(cache_.mail->device_status, 0);
    const auto state = moe_cache::test::Read(cache_.gpu.control, 1);
    // The pool's limit lets it copy every miss itself, with or without.
    EXPECT_EQ(state[0].inline_fill_max, moe_cache::kMaxFills);
    if (server_ == nullptr) {
      EXPECT_EQ(cache_.mail->request_seq, 0);
      EXPECT_EQ(state[0].inline_fills, Graph::kTopK);
      return;
    }
    server_->Stop();
    EXPECT_TRUE(server_->ok());
    // One layer, one plan, one doorbell, and nothing kept for the device.
    EXPECT_EQ(cache_.mail->request_seq, 1);
    EXPECT_EQ(cache_.mail->served_seq, 1);
    EXPECT_EQ(server_->requests(), 1);
    EXPECT_EQ(server_->fills(), Graph::kTopK);
    EXPECT_EQ(state[0].doorbells, 1);
    EXPECT_EQ(state[0].inline_fills, 0);
    EXPECT_EQ(state[0].inline_count, 0);
  }

 private:
  std::shared_ptr<LutMoeCacheBinding> binding_ =
      std::make_shared<LutMoeCacheBinding>();
  moe_cache::test::Cache cache_;
  void* pinned_ = nullptr;
  // Declared last: it stops before the cache and the pinned bank go away.
  std::unique_ptr<moe_cache::test::HostFillServer> server_;
};

struct EngineRun {
  std::string layers;
  std::vector<float> y;
};

// The places in `layers` of the dense LUT layers, in the order the builder
// numbered them: the order of their ops in the graph.
std::vector<size_t> LutLinearPlaces(const std::string& layers) {
  constexpr char kName[] = "lut_linear_trt_";
  std::map<long, size_t> places;  // By the builder's number.
  for (size_t at = layers.find(kName); at != std::string::npos;
       at = layers.find(kName, at + 1)) {
    long number = -1;
    for (size_t i = at + sizeof(kName) - 1;
         i < layers.size() && layers[i] >= '0' && layers[i] <= '9'; ++i) {
      number = (number < 0 ? 0 : number * 10) + (layers[i] - '0');
    }
    if (number >= 0) places.emplace(number, at);
  }
  std::vector<size_t> ordered;
  for (const auto& place : places) ordered.push_back(place.second);
  return ordered;
}

void BuildAndRun(int rows, bool streamed, bool anchor, EngineRun* run,
                 bool inline_fills = true, bool model_shape = false) {
  Switch enabled(kSwitch, "1");
  Switch fp32("LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS", "0");
  Switch anchors(kWindowedRouterAsapAnchorVariable, anchor ? "1" : "0");
  Graph g;
  g.Build(rows, streamed, /*composite=*/false, model_shape);
  ScopedTensorRtWeightStreamSources scope(&g.sources);
  ASSERT_TRUE(IsTensorRtOpSupported(g.Linear()));
  ASSERT_TRUE(IsTensorRtOpSupported(g.Moe()));
  auto built = BuildTensorRtEngine(g.Subgraph());
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  ASSERT_EQ(built->input_names.size(), 1);
  ASSERT_EQ(built->output_names.size(), 1);
  ASSERT_FALSE(built->engine.empty());

  Logger logger;
  Binder binder;
  auto prefetch = NewLutMoePrefetchCreator(&binder);
  auto stream = NewLutMoeStreamCreator(&binder);
  std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  ASSERT_TRUE(runtime->getPluginRegistry().registerCreator(*prefetch, ""));
  ASSERT_TRUE(runtime->getPluginRegistry().registerCreator(*stream, ""));
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(
      built->engine.data(), built->engine.size()));
  ASSERT_NE(engine, nullptr);
  std::unique_ptr<nvinfer1::IEngineInspector> inspector(engine->createEngineInspector());
  ASSERT_NE(inspector, nullptr);
  const char* json = inspector->getEngineInformation(nvinfer1::LayerInformationFormat::kJSON);
  ASSERT_NE(json, nullptr);
  run->layers = json;
  std::unique_ptr<nvinfer1::IExecutionContext> context(engine->createExecutionContext());
  ASSERT_NE(context, nullptr);
  if (streamed) {
    ASSERT_NO_FATAL_FAILURE(binder.Init(g, inline_fills));
  }
  std::vector<float> x(rows * Graph::kDim, 0.125f);
  for (int r = 0; r < rows; ++r) {
    x[r * Graph::kDim] = 1;
    x[r * Graph::kDim + 1] = 0.5f;
  }
  moe_cache::test::Buffer<float> input, output;
  ASSERT_NO_FATAL_FAILURE(input.Allocate(x.size()));
  ASSERT_NO_FATAL_FAILURE(output.Allocate(x.size()));
  ASSERT_NO_FATAL_FAILURE(input.Upload(x.data(), x.size()));
  ASSERT_TRUE(context->setTensorAddress(built->input_names.front().c_str(), input.data));
  ASSERT_TRUE(context->setTensorAddress(built->output_names.front().c_str(), output.data));
  cudaStream_t main;
  ASSERT_EQ(cudaStreamCreate(&main), cudaSuccess);
  const bool launched = context->enqueueV3(main);
  const auto status = cudaStreamSynchronize(main);
  EXPECT_EQ(cudaStreamDestroy(main), cudaSuccess);
  ASSERT_TRUE(launched);
  ASSERT_EQ(status, cudaSuccess);
  if (streamed) binder.Check();
  run->y = moe_cache::test::Read(output.data, x.size());
  if (model_shape) return;
  // The mixer halves x. Up weights are 1/16 and the two down matrices
  // contribute one hidden value each after applying the TopK weights.
  const double up = (1 + 0.5 + 62 * 0.125) * 0.5 / 16;
  const double clamped = 16 * std::tanh(up / 16);
  EXPECT_NEAR(run->y.front(), 2 * clamped * clamped, 1e-5);
}

TEST(LutMoePluginGraphTest, PrefetchIsAnchoredAheadOfTheMixer) {
  EngineRun run;
  ASSERT_NO_FATAL_FAILURE(BuildAndRun(8, true, true, &run));
  const auto prefetch = run.layers.find("lut_moe_prefetch_trt_");
  const auto mixer = run.layers.find("lut_linear_trt_");
  const auto stream = run.layers.find("lut_moe_stream_trt_");
  ASSERT_NE(prefetch, std::string::npos) << run.layers;
  ASSERT_NE(mixer, std::string::npos) << run.layers;
  ASSERT_NE(stream, std::string::npos) << run.layers;
  EXPECT_LT(prefetch, mixer) << run.layers;
  EXPECT_LT(mixer, stream) << run.layers;
  EXPECT_TRUE(run.layers.find("windowed_router_asap_anchor") != std::string::npos ||
              run.layers.find("Sele") != std::string::npos) << run.layers;

  // In the shape of the model the mixer feeds no expert: it reads the state
  // that the router's read reads, and still runs after the prefetch. Its
  // layers are the dense LUT layers behind the state, the read and the
  // projection.
  const size_t linear_layers =
      Graph::kLayersAheadOfMixer + Graph::kMixerLayers + Graph::kSharedLayers;
  EngineRun model;
  ASSERT_NO_FATAL_FAILURE(BuildAndRun(8, true, true, &model,
                                      /*inline_fills=*/true,
                                      /*model_shape=*/true));
  const auto model_prefetch = model.layers.find("lut_moe_prefetch_trt_");
  const auto model_stream = model.layers.find("lut_moe_stream_trt_");
  const std::vector<size_t> model_linear = LutLinearPlaces(model.layers);
  ASSERT_NE(model_prefetch, std::string::npos) << model.layers;
  ASSERT_NE(model_stream, std::string::npos) << model.layers;
  ASSERT_EQ(model_linear.size(), linear_layers) << model.layers;
  for (int i = 0; i < Graph::kMixerLayers; ++i) {
    const size_t mixer_layer = model_linear[Graph::kLayersAheadOfMixer + i];
    EXPECT_LT(model_prefetch, mixer_layer) << i << "\n" << model.layers;
    EXPECT_LT(mixer_layer, model_stream) << i << "\n" << model.layers;
  }
  EXPECT_TRUE(model.layers.find("windowed_router_asap_anchor") !=
                  std::string::npos ||
              model.layers.find("Sele") != std::string::npos)
      << model.layers;

  // With the anchor off this graph has the order the anchor is for: the engine
  // runs the mixer ahead of the prefetch. A graph without it shows nothing.
  EngineRun off;
  ASSERT_NO_FATAL_FAILURE(BuildAndRun(8, true, false, &off,
                                      /*inline_fills=*/true,
                                      /*model_shape=*/true));
  const auto off_prefetch = off.layers.find("lut_moe_prefetch_trt_");
  const auto off_stream = off.layers.find("lut_moe_stream_trt_");
  const std::vector<size_t> off_linear = LutLinearPlaces(off.layers);
  ASSERT_NE(off_prefetch, std::string::npos) << off.layers;
  ASSERT_NE(off_stream, std::string::npos) << off.layers;
  ASSERT_EQ(off_linear.size(), linear_layers) << off.layers;
  std::printf("[LUT_MOE_ANCHOR_OFF] prefetch=%zu mixer=%zu stream=%zu\n",
              off_prefetch,
              off_linear[Graph::kLayersAheadOfMixer + Graph::kMixerLayers - 1],
              off_stream);
  for (int i = 0; i < Graph::kMixerLayers; ++i) {
    const size_t mixer_layer = off_linear[Graph::kLayersAheadOfMixer + i];
    EXPECT_LT(mixer_layer, off_prefetch) << i << "\n" << off.layers;
  }
  EXPECT_LT(off_prefetch, off_stream) << off.layers;
}

TEST(LutMoePluginGraphTest, AnchorOffIsBitIdentical) {
  for (bool model_shape : {false, true}) {
    SCOPED_TRACE(model_shape);
    EngineRun on, off;
    ASSERT_NO_FATAL_FAILURE(BuildAndRun(1, true, true, &on,
                                        /*inline_fills=*/true, model_shape));
    ASSERT_NO_FATAL_FAILURE(BuildAndRun(1, true, false, &off,
                                        /*inline_fills=*/true, model_shape));
    EXPECT_EQ(off.layers.find("windowed_router_asap_anchor"),
              std::string::npos);
    EXPECT_EQ(off.layers.find("Sele"), std::string::npos);
    ASSERT_EQ(on.y.size(), off.y.size());
    EXPECT_EQ(
        std::memcmp(on.y.data(), off.y.data(), on.y.size() * sizeof(float)), 0);
  }
}

// The lowered graph with no fill kernel in it: the host serves the misses of
// the layer's plan, and the result is that of the resident lowering.
TEST(LutMoePluginGraphTest, StreamedWithoutInlineFillsIsBitIdentical) {
  for (int rows : {1, 8}) {
    SCOPED_TRACE(rows);
    EngineRun resident, streamed;
    ASSERT_NO_FATAL_FAILURE(BuildAndRun(rows, false, true, &resident));
    ASSERT_NO_FATAL_FAILURE(BuildAndRun(rows, true, true, &streamed,
                                        /*inline_fills=*/false));
    EXPECT_NE(streamed.layers.find("lut_moe_prefetch_trt_"), std::string::npos);
    ASSERT_EQ(resident.y.size(), streamed.y.size());
    EXPECT_EQ(std::memcmp(resident.y.data(), streamed.y.data(),
                          resident.y.size() * sizeof(float)), 0);
  }
}

TEST(LutMoePluginGraphTest, ResidentAndStreamedLoweringAreBitIdentical) {
  for (bool model_shape : {false, true}) {
    SCOPED_TRACE(model_shape);
    for (int rows : {1, 8}) {
      SCOPED_TRACE(rows);
      EngineRun resident, streamed;
      ASSERT_NO_FATAL_FAILURE(BuildAndRun(rows, false, true, &resident,
                                          /*inline_fills=*/true, model_shape));
      ASSERT_NO_FATAL_FAILURE(BuildAndRun(rows, true, true, &streamed,
                                          /*inline_fills=*/true, model_shape));
      EXPECT_NE(resident.layers.find("lut_moe_resident_trt_"),
                std::string::npos);
      EXPECT_EQ(resident.layers.find("lut_moe_prefetch"), std::string::npos);
      ASSERT_EQ(resident.y.size(), streamed.y.size());
      EXPECT_EQ(std::memcmp(resident.y.data(), streamed.y.data(),
                            resident.y.size() * sizeof(float)),
                0);
    }
  }
}

}  // namespace
}  // namespace litert::nvidia::lut_ops::test
