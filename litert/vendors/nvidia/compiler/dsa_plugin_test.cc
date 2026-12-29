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

#include "litert/vendors/nvidia/compiler/dsa_plugin.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/debugging/leak_check.h"  // from @com_google_absl
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/compiler/tensorrt_rtx_plugin_compat.h"
#include "NvInfer.h"
#include "litert/vendors/nvidia/trtllm/dsa_attention.h"
#include "litert/vendors/nvidia/trtllm/dsa_reference.h"

namespace litert::nvidia {
namespace {

namespace ref = dsa_reference;
using Type = nvinfer1::DataType;
using Bytes = std::vector<uint8_t>;
using Plugin = std::unique_ptr<nvinfer1::IPluginV3>;
using Context = std::unique_ptr<nvinfer1::IExecutionContext>;

constexpr int kDim = 64;
constexpr int kTopK = 16;
constexpr int kCapacity = 192;
// The first query switches from dense to sparse on replay.
constexpr std::array<int32_t, 2> kPositions = {3, 37};
using Results = std::array<std::vector<Bytes>, kPositions.size()>;

class TestLogger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kERROR) ADD_FAILURE() << message;
  }
};

struct DeviceBuffer {
  DeviceBuffer() = default;
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  ~DeviceBuffer() {
    if (ptr != nullptr) cudaFree(ptr);
  }
  void* ptr = nullptr;
};

struct Stream {
  Stream() = default;
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
  ~Stream() {
    if (stream != nullptr) cudaStreamDestroy(stream);
  }
  cudaStream_t stream = nullptr;
};

struct Tensor {
  const char* name;
  Type type;
  nvinfer1::Dims dims;
  Bytes data;
  int state_input = -1;  // Cache output's corresponding input, if any.
};
using Tensors = std::vector<Tensor>;

const nvinfer1::PluginFieldCollection* Fields(nvinfer1::IPluginV3& plugin) {
  auto* runtime = static_cast<nvinfer1::IPluginV3OneRuntime*>(
      plugin.getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  return runtime ? runtime->getFieldsToSerialize() : nullptr;
}

// Build the engine from the registry's reconstruction, not the source plugin.
void Serialize(TestLogger& logger, const char* name, Plugin source,
               const Tensors& inputs, const Tensors& outputs,
               std::unique_ptr<nvinfer1::IHostMemory>* plan) {
  EnsureDsaPluginsRegistered();
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator(name, "1", ""));
  ASSERT_NE(creator, nullptr);
  ASSERT_NE(source, nullptr);
  const auto* fields = Fields(*source);
  ASSERT_NE(fields, nullptr);
  Plugin rebuilt(creator->createPlugin(name, fields,
                                       nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(rebuilt, nullptr);
  // A lost positive weight scale, for example, need not change the ranking.
  const auto* copy = Fields(*rebuilt);
  ASSERT_NE(copy, nullptr);
  ASSERT_EQ(copy->nbFields, fields->nbFields);
  for (int i = 0; i < copy->nbFields; ++i) {
    const auto& a = fields->fields[i];
    const auto& b = copy->fields[i];
    ASSERT_STREQ(a.name, b.name);
    ASSERT_EQ(b.type, nvinfer1::PluginFieldType::kINT32);
    ASSERT_EQ(b.length, 1);
    ASSERT_NE(a.data, nullptr);
    ASSERT_NE(b.data, nullptr);
    EXPECT_EQ(std::memcmp(a.data, b.data, sizeof(int32_t)), 0) << a.name;
  }
  source.reset();

  std::unique_ptr<nvinfer1::IBuilder> builder(
      nvinfer1::createInferBuilder(logger));
  ASSERT_NE(builder, nullptr);
  std::unique_ptr<nvinfer1::INetworkDefinition> network(
      builder->createNetworkV2(/*flags=*/0));
  ASSERT_NE(network, nullptr);
  std::vector<nvinfer1::ITensor*> args;
  for (const auto& input : inputs) {
    args.push_back(network->addInput(input.name, input.type, input.dims));
    ASSERT_NE(args.back(), nullptr) << input.name;
  }
  auto* layer = tensorrt_rtx_1_5_0_99::AddPluginV3(
      *network, args.data(), args.size(), *rebuilt);
  ASSERT_NE(layer, nullptr);
  ASSERT_EQ(layer->getNbOutputs(), static_cast<int32_t>(outputs.size()));
  for (size_t i = 0; i < outputs.size(); ++i) {
    const auto& expected = outputs[i];
    SCOPED_TRACE(expected.name);
    auto* tensor = layer->getOutput(i);
    ASSERT_NE(tensor, nullptr);
    ASSERT_EQ(tensor->getType(), expected.type);
    const auto dims = tensor->getDimensions();
    ASSERT_EQ(dims.nbDims, expected.dims.nbDims);
    for (int d = 0; d < dims.nbDims; ++d) {
      ASSERT_EQ(dims.d[d], expected.dims.d[d]) << "axis=" << d;
    }
    tensor->setName(expected.name);
    network->markOutput(*tensor);
  }
  std::unique_ptr<nvinfer1::IBuilderConfig> config(
      builder->createBuilderConfig());
  ASSERT_NE(config, nullptr);
  plan->reset(builder->buildSerializedNetwork(*network, *config));
  ASSERT_NE(*plan, nullptr);
}

// Return the uncaptured, separate-buffer results at both positions. Check all
// other executions (including every state output) against them byte-for-byte.
void RunEngine(const char* name, Plugin plugin, Tensors inputs, int position,
               Tensors outputs, Results* plain) {
  TestLogger logger;
  std::unique_ptr<nvinfer1::IHostMemory> plan;
  ASSERT_NO_FATAL_FAILURE(
      Serialize(logger, name, std::move(plugin), inputs, outputs, &plan));
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(
      runtime->deserializeCudaEngine(plan->data(), plan->size()));
  ASSERT_NE(engine, nullptr);
  ASSERT_EQ(engine->getTensorLocation(inputs[position].name),
            nvinfer1::TensorLocation::kDEVICE);
  Stream stream;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream.stream, cudaStreamNonBlocking),
            cudaSuccess);
  std::vector<DeviceBuffer> in(inputs.size()), out(outputs.size());
  for (size_t i = 0; i < in.size(); ++i) {
    ASSERT_EQ(cudaMalloc(&in[i].ptr, inputs[i].data.size()), cudaSuccess);
  }
  for (size_t i = 0; i < out.size(); ++i) {
    ASSERT_EQ(cudaMalloc(&out[i].ptr, outputs[i].data.size()), cudaSuccess);
  }

  for (bool in_place : {false, true}) {
    if (in_place && outputs.size() == 1) break;  // Read-only attention.
    SCOPED_TRACE(::testing::Message() << "in_place=" << in_place);
    auto run = [&](Context ctx, bool capture) {
      ASSERT_NE(ctx, nullptr);
      for (size_t i = 0; i < inputs.size(); ++i) {
        ASSERT_TRUE(ctx->setTensorAddress(inputs[i].name, in[i].ptr));
      }
      std::vector<void*> dst(outputs.size());
      for (size_t i = 0; i < outputs.size(); ++i) {
        const int src = outputs[i].state_input;
        dst[i] = in_place && src >= 0 ? in[src].ptr : out[i].ptr;
        ASSERT_TRUE(ctx->setTensorAddress(outputs[i].name, dst[i]));
      }
      // Graph context: -1 warm-up, 0 capture, 1 replay. Keep addresses fixed
      // and restore the original cache before every invocation, even in place.
      for (int call = capture ? -1 : 0; call < 2; ++call) {
        const int step = std::max(call, 0);
        SCOPED_TRACE(::testing::Message() << "capture=" << capture
                                          << " call=" << call);
        std::memcpy(inputs[position].data.data(), &kPositions[step],
                    sizeof(int32_t));
        for (size_t i = 0; i < inputs.size(); ++i) {
          const Bytes& data = inputs[i].data;
          ASSERT_EQ(cudaMemcpyAsync(in[i].ptr, data.data(), data.size(),
                                    cudaMemcpyHostToDevice, stream.stream),
                    cudaSuccess);
        }
        for (size_t i = 0; i < outputs.size(); ++i) {
          if (dst[i] != out[i].ptr) continue;
          ASSERT_EQ(cudaMemsetAsync(dst[i], 0xa5, outputs[i].data.size(),
                                    stream.stream), cudaSuccess);
        }
        ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);
        ASSERT_TRUE(ctx->enqueueV3(stream.stream));
        ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);
        for (size_t i = 0; i < outputs.size(); ++i) {
          Bytes& data = outputs[i].data;
          ASSERT_EQ(cudaMemcpy(data.data(), dst[i], data.size(),
                               cudaMemcpyDeviceToHost), cudaSuccess);
          if (!capture && !in_place) {
            (*plain)[step].push_back(data);
          } else {
            EXPECT_EQ(data, (*plain)[step][i]) << outputs[i].name;
          }
        }
        // In particular, neither the read-only nor the separate-buffer writer
        // may mutate an input cache, even if it produced the right output.
        if (!in_place) {
          for (size_t i = 0; i < in.size(); ++i) {
            Bytes after(inputs[i].data.size());
            ASSERT_EQ(cudaMemcpy(after.data(), in[i].ptr, after.size(),
                                 cudaMemcpyDeviceToHost), cudaSuccess);
            EXPECT_EQ(after, inputs[i].data) << inputs[i].name;
          }
        }
      }
    };
    ASSERT_NO_FATAL_FAILURE(run(Context(engine->createExecutionContext()),
                                /*capture=*/false));
    // TensorRT-RTX retains small host allocations during whole-graph capture.
    absl::LeakCheckDisabler disable_for_capture;
    std::unique_ptr<nvinfer1::IRuntimeConfig> config(
        engine->createRuntimeConfig());
    ASSERT_NE(config, nullptr);
    ASSERT_TRUE(config->setCudaGraphStrategy(
        nvinfer1::CudaGraphStrategy::kWHOLE_GRAPH_CAPTURE));
    Context captured(engine->createExecutionContext(config.get()));
    ASSERT_NO_FATAL_FAILURE(run(std::move(captured), /*capture=*/true));
  }
  EXPECT_NE((*plain)[0][0], (*plain)[1][0]);
}

template <typename T>
Bytes AsBytes(const std::vector<T>& values) {
  Bytes data(values.size() * sizeof(T));
  std::memcpy(data.data(), values.data(), data.size());
  return data;
}

Bytes Encode(Type type, const std::vector<float>& values) {
  if (type == Type::kFLOAT) return AsBytes(values);
  std::vector<uint16_t> bits;
  bits.reserve(values.size());
  for (float v : values) {
    bits.push_back(type == Type::kHALF ? ref::FloatToHalfBits(v)
                                      : ref::FloatToBf16Bits(v));
  }
  return AsBytes(bits);
}

float Decode(Type type, const Bytes& data, size_t i) {
  if (type == Type::kFLOAT) {
    float v;
    std::memcpy(&v, data.data() + i * sizeof(v), sizeof(v));
    return v;
  }
  uint16_t bits;
  std::memcpy(&bits, data.data() + i * sizeof(bits), sizeof(bits));
  return type == Type::kHALF ? ref::HalfBitsToFloat(bits)
                             : ref::Bf16BitsToFloat(bits);
}

// Dyadic values representable in every activation type. A fixed maximum in
// cache rows makes the INT8 scale exactly 1/128, including on the write path.
std::vector<float> Values(int count, uint32_t seed) {
  std::vector<float> values(count);
  for (float& v : values) {
    seed = seed * 1664525u + 1013904223u;
    v = (static_cast<int>(seed >> 29) - 4) / 8.0f;
  }
  return values;
}

std::vector<float> CacheRows(int count, uint32_t seed) {
  auto rows = Values(count * kDim, seed);
  for (int i = 0; i < count; ++i) rows[(i + 1) * kDim - 1] = 127.0f / 128;
  return rows;
}

Bytes Cache(int type, int count, uint32_t seed) {
  const auto values = CacheRows(count, seed);
  const size_t stride = ref::RowBytes(type, kDim);
  Bytes bytes(count * stride);
  for (int i = 0; i < count; ++i) {
    ref::StoreRow(type, kDim, &values[i * kDim], &bytes[i * stride]);
  }
  return bytes;
}

struct Format {
  const char* name;
  Type act, cache;
  int act_code, cache_code;
  int Width() const { return cache == Type::kINT8 ? kDim + 4 : kDim; }
};
using Param = std::tuple<Format, int>;
class DsaPluginTest : public ::testing::TestWithParam<Param> {};

TEST_P(DsaPluginTest, IndexerSelectsExactIdsAndUpdatesCache) {
  const auto& [f, t] = GetParam();
  constexpr int kHeads = 2;
  constexpr int kInputDim = 16;
  const LiteRtNvidiaDsaIndexerParams p{
      1, t, kHeads, kDim, kInputDim, kCapacity, kTopK,
      f.act_code, f.cache_code, /*norm_eps=*/0.75f, /*weight_scale=*/0.25f};
  const auto q = Values(t * kHeads * kDim, 1);
  auto k = Values(t * kDim, 2);
  // Mean 0, variance 1/4: normalization is exact even with nonzero gains.
  for (size_t i = 0; i < k.size(); i += 2) {
    k[i] = k[i] < 0 ? -0.5f : 0.5f;
    k[i + 1] = -k[i];
  }
  const auto x = Values(t * kInputDim, 3);
  const auto proj = Values(kHeads * kInputDim, 4);
  auto gain = Values(kDim, 5);
  gain.back() = 0;
  const auto bias = CacheRows(1, 6);
  const auto cache = Cache(f.cache_code, kCapacity, 7);
  const nvinfer1::Dims3 cache_dims{1, kCapacity, f.Width()};
  Tensors inputs = {
      {"q", f.act, {4, {1, t, kHeads, kDim}}, Encode(f.act, q)},
      {"k", f.act, {3, {1, t, kDim}}, Encode(f.act, k)},
      {"x", f.act, {3, {1, t, kInputDim}}, Encode(f.act, x)},
      {"proj", Type::kFLOAT, {2, {kHeads, kInputDim}}, AsBytes(proj)},
      {"gain", Type::kFLOAT, {1, {kDim}}, AsBytes(gain)},
      {"bias", Type::kFLOAT, {1, {kDim}}, AsBytes(bias)},
      {"cache", f.cache, cache_dims, cache},
      {"start_pos", Type::kINT32, {1, {1}}, Bytes(sizeof(int32_t))}};
  Tensors outputs = {
      {"ids", Type::kINT32, {3, {1, t, kTopK}},
       Bytes(t * kTopK * sizeof(int32_t))},
      {"updated", f.cache, cache_dims, Bytes(cache.size()), 6}};

  Plugin plugin(CreateDsaIndexerPlugin({kTopK, p.norm_eps, p.weight_scale}));
  Results plain;
  ASSERT_NO_FATAL_FAILURE(RunEngine("LiteRtNvidiaDsaIndexer", std::move(plugin),
                                    std::move(inputs), /*position=*/7,
                                    std::move(outputs), &plain));
  for (size_t i = 0; i < kPositions.size(); ++i) {
    SCOPED_TRACE(kPositions[i]);
    auto expected = cache;
    std::vector<int32_t> ids(t * kTopK);
    ref::Indexer(p, q.data(), k.data(), x.data(), proj.data(), gain.data(),
                 bias.data(), expected.data(), kPositions[i], ids.data());
    EXPECT_EQ(plain[i][0], AsBytes(ids));
    EXPECT_EQ(plain[i][1], expected);
  }
}

void CheckAttention(const Param& param, bool write,
                    bool cache_token_major = false) {
  const auto& [f, t] = param;
  constexpr int kHeads = 4;
  const int kv_heads = cache_token_major ? 1 : 2;
  const LiteRtNvidiaDsaAttentionParams p{
      1, t, kHeads, kv_heads, kDim, kCapacity, kTopK,
      f.act_code, f.cache_code, write, /*scale=*/0.1875f};
  const auto q = Values(t * kHeads * kDim, 8);
  const auto kc = Cache(f.cache_code, kv_heads * kCapacity, 9);
  const auto vc = Cache(f.cache_code, kv_heads * kCapacity, 10);
  const auto k = CacheRows(t * kv_heads, 11);
  const auto v = CacheRows(t * kv_heads, 12);
  std::vector<int32_t> ids(t * kTopK);
  for (int row = 0; row < t; ++row) {
    for (int slot = 0; slot < kTopK; ++slot) {
      ids[row * kTopK + slot] = kPositions[1] + row - 3 * slot;
    }
  }
  const nvinfer1::Dims4 q_dims{1, t, kHeads, kDim};
  const nvinfer1::Dims4 cache_dims =
      cache_token_major ? nvinfer1::Dims4{1, kCapacity, 1, f.Width()}
                        : nvinfer1::Dims4{1, kv_heads, kCapacity, f.Width()};
  Tensors inputs = {
      {"q", f.act, q_dims, Encode(f.act, q)},
      {"kc", f.cache, cache_dims, kc},
      {"vc", f.cache, cache_dims, vc},
      {"ids", Type::kINT32, {3, {1, t, kTopK}}, AsBytes(ids)},
      {"start_pos", Type::kINT32, {1, {1}}, Bytes(sizeof(int32_t))}};
  Tensors outputs = {{"out", f.act, q_dims, Bytes(inputs[0].data.size())}};
  if (write) {
    const nvinfer1::Dims4 new_dims{1, t, kv_heads, kDim};
    inputs.push_back({"k", f.act, new_dims, Encode(f.act, k)});
    inputs.push_back({"v", f.act, new_dims, Encode(f.act, v)});
    outputs.push_back({"updated_k", f.cache, cache_dims, Bytes(kc.size()), 1});
    outputs.push_back({"updated_v", f.cache, cache_dims, Bytes(vc.size()), 2});
  }

  Plugin plugin(
      CreateDsaSparseAttentionPlugin({p.scale, write, cache_token_major}));
  Results plain;
  ASSERT_NO_FATAL_FAILURE(RunEngine(
      "LiteRtNvidiaDsaSparseAttention", std::move(plugin), std::move(inputs),
      /*position=*/4, std::move(outputs), &plain));
  const double tol = f.act == Type::kFLOAT ? 1e-4 : 5e-3;
  for (size_t i = 0; i < kPositions.size(); ++i) {
    SCOPED_TRACE(kPositions[i]);
    auto expected_k = kc, expected_v = vc;
    std::vector<double> expected(q.size());
    ref::SparseAttention(p, q.data(), expected_k.data(), expected_v.data(),
                         ids.data(), kPositions[i], write ? k.data() : nullptr,
                         write ? v.data() : nullptr, expected.data());
    if (write) {
      EXPECT_EQ(plain[i][1], expected_k);
      EXPECT_EQ(plain[i][2], expected_v);
    }
    for (size_t j = 0; j < expected.size(); ++j) {
      ASSERT_NEAR(Decode(f.act, plain[i][0], j), expected[j],
                  tol * std::max(1.0, std::abs(expected[j]))) << j;
    }
  }
}

TEST_P(DsaPluginTest, AttentionReadsExistingCaches) {
  CheckAttention(GetParam(), /*write=*/false);
}

TEST_P(DsaPluginTest, AttentionReadsTokenMajorMqaCaches) {
  CheckAttention(GetParam(), /*write=*/false, /*cache_token_major=*/true);
}

TEST_P(DsaPluginTest, AttentionWritesBothCachesBeforeReading) {
  CheckAttention(GetParam(), /*write=*/true);
}

TEST(DsaPluginCompatibilityTest, AttentionLoadsTwoFieldEngineAndBf16Cache) {
  EnsureDsaPluginsRegistered();
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator(kDsaSparseAttentionPluginName, "1", ""));
  ASSERT_NE(creator, nullptr);
  const auto words = DsaSparseAttentionPluginToFields({0.1875f, false});
  const nvinfer1::PluginField legacy_fields[] = {
      {"scale_bits", &words[0], nvinfer1::PluginFieldType::kINT32, 1},
      {"has_write", &words[1], nvinfer1::PluginFieldType::kINT32, 1}};
  const nvinfer1::PluginFieldCollection fc{2, legacy_fields};
  Plugin plugin(creator->createPlugin(kDsaSparseAttentionPluginName, &fc,
                                      nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(plugin, nullptr);

  constexpr int kHeads = 4;
  constexpr int kKvHeads = 1;
  const LiteRtNvidiaDsaAttentionParams p{
      1, 1, kHeads, kKvHeads, kDim, kCapacity, kTopK,
      kLiteRtNvidiaDsaBFloat16, kLiteRtNvidiaDsaBFloat16, /*write=*/0,
      /*scale=*/0.1875f};
  const auto q = Values(kHeads * kDim, 21);
  const auto kc = Cache(kLiteRtNvidiaDsaBFloat16, kCapacity, 22);
  const auto vc = Cache(kLiteRtNvidiaDsaBFloat16, kCapacity, 23);
  std::vector<int32_t> ids(kTopK);
  for (int slot = 0; slot < kTopK; ++slot) ids[slot] = kPositions[1] - 2 * slot;
  const nvinfer1::Dims4 q_dims{1, 1, kHeads, kDim};
  const nvinfer1::Dims4 cache_dims{1, kKvHeads, kCapacity, kDim};
  Tensors inputs = {
      {"q", Type::kBF16, q_dims, Encode(Type::kBF16, q)},
      {"kc", Type::kBF16, cache_dims, kc},
      {"vc", Type::kBF16, cache_dims, vc},
      {"ids", Type::kINT32, {3, {1, 1, kTopK}}, AsBytes(ids)},
      {"start_pos", Type::kINT32, {1, {1}}, Bytes(sizeof(int32_t))}};
  Tensors outputs = {{"out", Type::kBF16, q_dims, Bytes(inputs[0].data.size())}};
  Results plain;
  ASSERT_NO_FATAL_FAILURE(RunEngine(
      kDsaSparseAttentionPluginName, std::move(plugin), std::move(inputs),
      /*position=*/4, std::move(outputs), &plain));
  for (size_t i = 0; i < kPositions.size(); ++i) {
    SCOPED_TRACE(kPositions[i]);
    auto expected_k = kc, expected_v = vc;
    std::vector<double> expected(q.size());
    ref::SparseAttention(p, q.data(), expected_k.data(), expected_v.data(),
                         ids.data(), kPositions[i], nullptr, nullptr,
                         expected.data());
    for (size_t j = 0; j < expected.size(); ++j) {
      ASSERT_NEAR(Decode(Type::kBF16, plain[i][0], j), expected[j],
                  5e-3 * std::max(1.0, std::abs(expected[j]))) << j;
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    Serialized, DsaPluginTest,
    ::testing::Combine(
        ::testing::Values(
            Format{"Float", Type::kFLOAT, Type::kFLOAT,
                   kLiteRtNvidiaDsaFloat32, kLiteRtNvidiaDsaFloat32},
            Format{"Half", Type::kHALF, Type::kHALF,
                   kLiteRtNvidiaDsaFloat16, kLiteRtNvidiaDsaFloat16},
            Format{"Bf16Int8Rows", Type::kBF16, Type::kINT8,
                   kLiteRtNvidiaDsaBFloat16, kLiteRtNvidiaDsaInt8Rows}),
        ::testing::Values(1, 128)),
    [](const ::testing::TestParamInfo<Param>& info) {
      return std::string(std::get<0>(info.param).name) + "T" +
             std::to_string(std::get<1>(info.param));
    });

}  // namespace
}  // namespace litert::nvidia
