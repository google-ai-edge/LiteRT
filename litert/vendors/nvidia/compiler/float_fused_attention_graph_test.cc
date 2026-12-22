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

// odml.fused_sdpa_cache_update over float ring caches kept in place
// (float_fused_attention.h), as a graph holds it, lowered by the graph
// builder:
//  - the engine declares the caches as a decode step's odml.cache_update
//    over the same caches does (FP16, the values as [B, H, S, D]) and writes
//    them in place;
//  - run step by step over the caches' own buffers, the attention holds to
//    the host reference of the composite's decomposition and the caches, bit
//    for bit, to its ring write: whole chunks, across the ring's end, a
//    partial chunk, and a negative position that writes nothing;
//  - with LITERT_NVIDIA_TENSORRT_FLOAT_FUSED_ATTENTION=0 the composite is
//    not taken, and the compile log's token says why.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_model_types.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/cache_layout.h"
#include "litert/vendors/nvidia/compiler/float_fused_attention.h"
#include "litert/vendors/nvidia/compiler/quant_attention_test_graph.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "litert/vendors/nvidia/tensorrt_logger.h"
#include "NvInfer.h"
#include "litert/vendors/nvidia/trtllm/general_attention_reference.h"

namespace {

namespace ref = litert::nvidia::general_reference;
using litert::nvidia::quant_test::Graph;

constexpr auto kF32 = kLiteRtElementTypeFloat32;
constexpr auto kI32 = kLiteRtElementTypeInt32;
constexpr auto kBool = kLiteRtElementTypeBool;

// A block the tiled kernels take: depth 256, whose blocks own 128 query rows,
// and a ring of whole tiles of 16 keys that is no power of two.
constexpr int kHeads = 2;
constexpr int kDepth = 256;
constexpr int kRing = 272;
constexpr int kTokens = 128;
constexpr char kSwitch[] = "LITERT_NVIDIA_TENSORRT_FLOAT_FUSED_ATTENTION";

void SetEnvironment(const char* name, const char* value) {
#ifdef _WIN32
  _putenv_s(name, value == nullptr ? "" : value);
#else
  if (value == nullptr) {
    unsetenv(name);
  } else {
    setenv(name, value, 1);
  }
#endif
}

// Round to nearest even; the test values stay inside the FP16 range.
uint16_t FloatToHalfBits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000;
  const int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xFF) - 112;
  uint32_t mantissa = bits & 0x7FFFFF;
  if (exponent <= 0) {
    if (exponent < -10) {
      return static_cast<uint16_t>(sign);
    }
    mantissa |= 0x800000;
    const uint32_t shift = static_cast<uint32_t>(14 - exponent);
    uint32_t half = mantissa >> shift;
    const uint32_t rest = mantissa & ((1u << shift) - 1);
    const uint32_t halfway = 1u << (shift - 1);
    if (rest > halfway || (rest == halfway && (half & 1))) {
      ++half;
    }
    return static_cast<uint16_t>(sign | half);
  }
  if (exponent >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00);
  }
  uint32_t half =
      sign | (static_cast<uint32_t>(exponent) << 10) | (mantissa >> 13);
  const uint32_t rest = mantissa & 0x1FFF;
  if (rest > 0x1000 || (rest == 0x1000 && (half & 1))) {
    ++half;
  }
  return static_cast<uint16_t>(half);
}

template <typename T>
std::vector<uint8_t> Bytes(const std::vector<T>& values) {
  std::vector<uint8_t> bytes(values.size() * sizeof(T));
  std::memcpy(bytes.data(), values.data(), bytes.size());
  return bytes;
}

// Values that FLOAT32, BF16 and FP16 all hold exactly: seven-bit integers
// over a power of two. The engine computes in BF16 and stores the caches in
// FP16, so such values cross both without rounding.
class ExactValues {
 public:
  explicit ExactValues(uint32_t seed) : state_(seed * 2654435761u + 7u) {}
  uint32_t NextBits() {
    state_ ^= state_ << 13;
    state_ ^= state_ >> 17;
    state_ ^= state_ << 5;
    return state_;
  }
  std::vector<float> Values(size_t count, float denominator) {
    std::vector<float> values(count);
    for (auto& value : values) {
      const int numerator = static_cast<int>(NextBits() >> 9) % 255 - 127;
      value = static_cast<float>(numerator) / denominator;
    }
    return values;
  }

 private:
  uint32_t state_;
};

// The composite over FLOAT32 caches. Inputs: q, k cache, v cache, k, v,
// mask, params. Outputs: the attention and the two caches.
LiteRtOpT& BuildFusedBlock(Graph* graph, int ring = kRing) {
  auto& q = graph->Input("q", kF32, {1, kHeads, kTokens, kDepth});
  auto& k_cache = graph->Input("kv_cache_k_0", kF32, {1, kHeads, ring, kDepth});
  auto& v_cache = graph->Input("kv_cache_v_0", kF32, {1, kHeads, kDepth, ring});
  auto& k = graph->Input("k", kF32, {1, kHeads, kTokens, kDepth});
  auto& v = graph->Input("v", kF32, {1, kHeads, kDepth, kTokens});
  auto& mask =
      graph->Input("local_mask", kBool, {1, 1, kTokens, ring + kTokens});
  auto& params = graph->Input("param_tensor", kI32, {1, 1, 1, 7});
  auto& attention =
      graph->Tensor("attention", kF32, {1, kHeads, kTokens, kDepth});
  auto& k_out =
      graph->Tensor("kv_cache_k_0_out", kF32, {1, kHeads, ring, kDepth});
  auto& v_out =
      graph->Tensor("kv_cache_v_0_out", kF32, {1, kHeads, kDepth, ring});
  auto& op = graph->Composite(litert::nvidia::kFusedSdpaCompositeName,
                              [ring](flexbuffers::Builder* attributes) {
                                attributes->Int("cache_size", ring);
                                attributes->Bool("update_cache", true);
                              },
                              {&q, &k_cache, &v_cache, &k, &v, &mask, &params},
                              {&attention, &k_out, &v_out});
  graph->Output(attention);
  graph->Output(k_out);
  graph->Output(v_out);
  return op;
}

// A decode step over the same caches: odml.cache_update of one token, then
// odml.sdpa_transposed over the updated caches. Inputs: k, v, params, k
// cache, v cache, k start, v start, q, mask. Outputs: the two caches and the
// attention.
void BuildDecodeBlock(Graph* graph) {
  auto& k = graph->Input("k", kF32, {1, kHeads, 1, kDepth});
  auto& v = graph->Input("v", kF32, {1, kHeads, 1, kDepth});
  auto& params = graph->Input("param_tensor", kI32, {1, 1, 1, 7});
  auto& k_cache =
      graph->Input("kv_cache_k_0", kF32, {1, kHeads, kRing, kDepth});
  auto& v_cache =
      graph->Input("kv_cache_v_0", kF32, {1, kHeads, kDepth, kRing});
  auto& k_start = graph->Input("k_start", kI32, {4});
  auto& v_start = graph->Input("v_start", kI32, {4});
  auto& q = graph->Input("q", kF32, {1, kHeads, 1, kDepth});
  auto& mask = graph->Input("local_mask", kBool, {1, 1, 1, kRing});
  auto& k_out =
      graph->Tensor("kv_cache_k_0_out", kF32, {1, kHeads, kRing, kDepth});
  auto& v_out =
      graph->Tensor("kv_cache_v_0_out", kF32, {1, kHeads, kDepth, kRing});
  graph->Composite("odml.cache_update",
                   [](flexbuffers::Builder* attributes) {
                     attributes->Int("cache_size", kRing);
                     attributes->Int("head_size", kDepth);
                   },
                   {&k, &v, &params, &k_cache, &v_cache, &k_start, &v_start},
                   {&k_out, &v_out});
  graph->Output(k_out);
  graph->Output(v_out);
  auto& attention = graph->Tensor("attention", kF32, {1, kHeads, 1, kDepth});
  graph->Composite("odml.sdpa_transposed",
                   [](flexbuffers::Builder* attributes) {
                     attributes->Int("k_ts_idx", 2);
                     attributes->Float("scale", 1.0f);
                     attributes->Int("v_ts_idx", 3);
                   },
                   {&q, &k_out, &v_out, &mask, &params}, {&attention});
  graph->Output(attention);
}

litert::compiler::Op View(LiteRtOpT& op) {
  return litert::compiler::Op(LrtGetCompilerContext(), &op);
}

// The engine of a graph with a device buffer per input and output; the
// outputs `aliases` names share an input's buffer, as the runtime binds
// caches.
class Session {
 public:
  void Build(Graph* graph, const std::vector<std::pair<int, int>>& aliases) {
    const litert::compiler::Subgraph subgraph(LrtGetCompilerContext(),
                                              &graph->Get());
    for (const auto& op : subgraph.Ops()) {
      ASSERT_TRUE(litert::nvidia::IsTensorRtOpSupported(op))
          << "op code " << op.Code();
    }
    auto built = litert::nvidia::BuildTensorRtEngine(subgraph);
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    input_names_ = built->input_names;
    output_names_ = built->output_names;
    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    engine_.reset(runtime_->deserializeCudaEngine(built->engine.data(),
                                                  built->engine.size()));
    ASSERT_NE(engine_, nullptr);
    std::unique_ptr<nvinfer1::IEngineInspector> inspector(
        engine_->createEngineInspector());
    layers_ = inspector->getEngineInformation(
        nvinfer1::LayerInformationFormat::kJSON);
    context_.reset(engine_->createExecutionContext());
    ASSERT_NE(context_, nullptr);
    for (const auto& name : input_names_) {
      input_bytes_.push_back(TensorBytes(name));
      void* pointer = nullptr;
      ASSERT_EQ(cudaMalloc(&pointer, input_bytes_.back()), cudaSuccess);
      inputs_.push_back(pointer);
      ASSERT_TRUE(context_->setTensorAddress(name.c_str(), pointer));
    }
    outputs_.assign(output_names_.size(), nullptr);
    for (const auto& [output, input] : aliases) {
      outputs_[output] = inputs_[input];
    }
    for (size_t i = 0; i < output_names_.size(); ++i) {
      output_bytes_.push_back(TensorBytes(output_names_[i]));
      if (outputs_[i] == nullptr) {
        ASSERT_EQ(cudaMalloc(&outputs_[i], output_bytes_[i]), cudaSuccess);
        owned_.push_back(outputs_[i]);
      }
      ASSERT_TRUE(
          context_->setTensorAddress(output_names_[i].c_str(), outputs_[i]));
    }
    ASSERT_EQ(cudaStreamCreate(&stream_), cudaSuccess);
  }

  ~Session() {
    if (stream_ != nullptr) cudaStreamDestroy(stream_);
    for (void* pointer : inputs_) cudaFree(pointer);
    for (void* pointer : owned_) cudaFree(pointer);
  }

  void SetInput(int index, const std::vector<uint8_t>& bytes) {
    ASSERT_EQ(bytes.size(), input_bytes_[index]) << input_names_[index];
    ASSERT_EQ(cudaMemcpy(inputs_[index], bytes.data(), bytes.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }
  void Run() {
    ASSERT_TRUE(context_->enqueueV3(stream_));
    ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
  }
  std::vector<uint8_t> Output(int index) {
    std::vector<uint8_t> host(output_bytes_[index]);
    EXPECT_EQ(cudaMemcpy(host.data(), outputs_[index], host.size(),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return host;
  }
  template <typename T>
  std::vector<T> OutputAs(int index) {
    const auto bytes = Output(index);
    std::vector<T> values(bytes.size() / sizeof(T));
    std::memcpy(values.data(), bytes.data(), values.size() * sizeof(T));
    return values;
  }
  bool LayersMention(const std::string& text) const {
    return layers_.find(text) != std::string::npos;
  }
  const nvinfer1::ICudaEngine& engine() const { return *engine_; }
  const std::string& input_name(int index) const { return input_names_[index]; }
  const std::string& output_name(int index) const {
    return output_names_[index];
  }

 private:
  size_t TensorBytes(const std::string& name) const {
    const auto dims = engine_->getTensorShape(name.c_str());
    size_t count = 1;
    for (int i = 0; i < dims.nbDims; ++i) count *= dims.d[i];
    switch (engine_->getTensorDataType(name.c_str())) {
      case nvinfer1::DataType::kINT8:
      case nvinfer1::DataType::kBOOL:
      case nvinfer1::DataType::kUINT8:
        return count;
      case nvinfer1::DataType::kHALF:
      case nvinfer1::DataType::kBF16:
        return count * 2;
      default:
        return count * 4;
    }
  }

  litert::nvidia::TensorRtLogger logger_;
  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
  std::vector<std::string> input_names_, output_names_;
  std::vector<void*> inputs_, outputs_, owned_;
  std::vector<size_t> input_bytes_, output_bytes_;
  std::string layers_;
  cudaStream_t stream_ = nullptr;
};

// How an engine declares a cache at its boundary.
struct CacheTensor {
  nvinfer1::DataType type;
  std::vector<int64_t> dims;
  bool value_rows;  // the name says the values are held as [B, H, S, D]
  bool operator==(const CacheTensor& other) const {
    return type == other.type && dims == other.dims &&
           value_rows == other.value_rows;
  }
};

CacheTensor CacheTensorOf(const Session& session, const std::string& name) {
  const auto dims = session.engine().getTensorShape(name.c_str());
  CacheTensor cache;
  cache.type = session.engine().getTensorDataType(name.c_str());
  cache.dims.assign(dims.d, dims.d + dims.nbDims);
  cache.value_rows = litert::nvidia::IsTransposedValueCacheTensor(name);
  return cache;
}

class FloatFusedAttentionGraphTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
      GTEST_SKIP() << "no CUDA device";
    }
    SetEnvironment(kSwitch, nullptr);
  }
  void TearDown() override { SetEnvironment(kSwitch, nullptr); }
};

TEST_F(FloatFusedAttentionGraphTest, KeepsTheCachesInPlaceAsADecodeStepDoes) {
  Graph fused;
  BuildFusedBlock(&fused);
  Session prefill;
  ASSERT_NO_FATAL_FAILURE(prefill.Build(&fused, {{1, 1}, {2, 2}}));
  EXPECT_TRUE(prefill.LayersMention("cuda_prefill_attention"));
  EXPECT_TRUE(prefill.LayersMention("cache_update_forward_attention"));

  // FP16 rows [1, H, S, D] for both caches, the value cache named as rows.
  const std::vector<int64_t> rows = {1, kHeads, kRing, kDepth};
  for (int i = 0; i < 2; ++i) {
    SCOPED_TRACE(i == 0 ? "key cache" : "value cache");
    const CacheTensor in = CacheTensorOf(prefill, prefill.input_name(1 + i));
    const CacheTensor out = CacheTensorOf(prefill, prefill.output_name(1 + i));
    EXPECT_EQ(in.type, nvinfer1::DataType::kHALF);
    EXPECT_EQ(in.dims, rows);
    EXPECT_EQ(in.value_rows, i == 1);
    EXPECT_TRUE(out == in);
    // The engine writes the cache over its input.
    EXPECT_STREQ(prefill.engine().getAliasedInputTensor(
                     prefill.output_name(1 + i).c_str()),
                 prefill.input_name(1 + i).c_str());
  }

  // A decode step's engine over the same caches declares them the same way:
  // the two engines share the buffers.
  Graph step;
  BuildDecodeBlock(&step);
  Session decode;
  ASSERT_NO_FATAL_FAILURE(decode.Build(&step, {{0, 3}, {1, 4}}));
  for (int i = 0; i < 2; ++i) {
    SCOPED_TRACE(i == 0 ? "key cache" : "value cache");
    const CacheTensor prefill_in =
        CacheTensorOf(prefill, prefill.input_name(1 + i));
    EXPECT_TRUE(CacheTensorOf(decode, decode.input_name(3 + i)) == prefill_in);
    EXPECT_TRUE(CacheTensorOf(decode, decode.output_name(i)) == prefill_in);
  }
}

TEST_F(FloatFusedAttentionGraphTest, AttendsAndWritesTheRingStepByStep) {
  Graph graph;
  BuildFusedBlock(&graph);
  Session session;
  ASSERT_NO_FATAL_FAILURE(session.Build(&graph, {{1, 1}, {2, 2}}));

  ExactValues random(41);
  const size_t cache_count = static_cast<size_t>(kHeads) * kRing * kDepth;
  const size_t chunk_count = static_cast<size_t>(kHeads) * kTokens * kDepth;
  const int keys = kRing + kTokens;
  // The caches as the engine holds them: rows [H, S, D], the values too.
  std::vector<float> k_cache = random.Values(cache_count, 128.0f);
  std::vector<float> v_cache = random.Values(cache_count, 32.0f);
  const auto half_bits = [](const std::vector<float>& values) {
    std::vector<uint16_t> bits(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
      bits[i] = FloatToHalfBits(values[i]);
    }
    return bits;
  };
  session.SetInput(1, Bytes(half_bits(k_cache)));
  session.SetInput(2, Bytes(half_bits(v_cache)));

  // p0 and p1 of each step: a whole chunk, one across the ring's end, a
  // partial chunk, a partial chunk across the end, and a negative position.
  const std::vector<std::pair<int32_t, int32_t>> steps = {
      {3, 3 + kTokens},  {kRing - 5, kRing - 5 + kTokens},
      {40, 47},          {kRing - 3, kRing + 4},
      {-1, kTokens - 1},
  };
  for (const auto& [p0, p1] : steps) {
    SCOPED_TRACE(::testing::Message() << "p0 " << p0 << " p1 " << p1);
    const std::vector<float> q = random.Values(chunk_count, 128.0f);
    const std::vector<float> k = random.Values(chunk_count, 128.0f);
    const std::vector<float> v_rows = random.Values(chunk_count, 32.0f);
    // The values as the composite takes them, [H, D, M].
    std::vector<float> v_columns(chunk_count);
    for (int h = 0; h < kHeads; ++h) {
      for (int t = 0; t < kTokens; ++t) {
        for (int d = 0; d < kDepth; ++d) {
          v_columns[(static_cast<size_t>(h) * kDepth + d) * kTokens + t] =
              v_rows[(static_cast<size_t>(h) * kTokens + t) * kDepth + d];
        }
      }
    }
    // Token t sees about three in four of the cached keys and the chunk's
    // tokens up to itself.
    std::vector<uint8_t> mask(static_cast<size_t>(kTokens) * keys, 0);
    for (int t = 0; t < kTokens; ++t) {
      uint8_t* row = mask.data() + static_cast<size_t>(t) * keys;
      for (int j = 0; j < kRing; ++j) {
        row[j] = (random.NextBits() >> 9) % 4 != 0 ? 1 : 0;
      }
      for (int j = 0; j <= t; ++j) {
        row[kRing + j] = 1;
      }
    }
    session.SetInput(0, Bytes(q));
    session.SetInput(3, Bytes(k));
    session.SetInput(4, Bytes(v_columns));
    session.SetInput(5, mask);
    session.SetInput(6, Bytes(std::vector<int32_t>{p0, p1, 0, 0, 0, 0, 0}));
    ASSERT_NO_FATAL_FAILURE(session.Run());

    // The attention over the caches as they were, followed by the chunk.
    ref::Caches host;
    host.heads = kHeads;
    host.len = kRing;
    host.depth = kDepth;
    host.bits = 0;
    host.k = k_cache;
    host.v.resize(cache_count);
    for (int h = 0; h < kHeads; ++h) {
      for (int j = 0; j < kRing; ++j) {
        for (int d = 0; d < kDepth; ++d) {
          host.v[(static_cast<size_t>(h) * kDepth + d) * kRing + j] =
              v_cache[(static_cast<size_t>(h) * kRing + j) * kDepth + d];
        }
      }
    }
    ref::AttentionCase attention;
    attention.kv_heads = kHeads;
    attention.rows = kTokens;
    attention.depth = kDepth;
    attention.new_len = kTokens;
    attention.mask_rows = kTokens;
    attention.bool_mask = true;
    const std::vector<double> want =
        ref::Attention(attention, host, q, k, v_rows,
                       std::vector<float>(mask.begin(), mask.end()));
    const std::vector<float> got = session.OutputAs<float>(0);
    ASSERT_EQ(got.size(), want.size());
    // The engine's attention is BF16 inside: the tolerance of the tiled
    // kernels' own test for BF16.
    for (int row = 0; row < kHeads * kTokens; ++row) {
      double worst = 0.0;
      double scale = 1.0;
      for (int d = 0; d < kDepth; ++d) {
        const size_t i = static_cast<size_t>(row) * kDepth + d;
        ASSERT_TRUE(std::isfinite(got[i])) << "row " << row << " dim " << d;
        worst = std::max(worst, std::fabs(got[i] - want[i]));
        scale = std::max(scale, std::fabs(want[i]));
      }
      ASSERT_LE(worst, 1.0e-2 * scale) << "row " << row;
    }

    // The composite's ring write (trtllm/general_attention.h): of the
    // chunk's clamp(p1 - p0, 0, M) valid tokens, token t in slot
    // (p0 + t) % S, none when p0 < 0.
    if (p0 >= 0) {
      const int valid = std::min(std::max(p1 - p0, 0), kTokens);
      for (int h = 0; h < kHeads; ++h) {
        for (int t = 0; t < valid; ++t) {
          const int slot = (p0 + t) % kRing;
          const size_t from = (static_cast<size_t>(h) * kTokens + t) * kDepth;
          const size_t to = (static_cast<size_t>(h) * kRing + slot) * kDepth;
          std::copy_n(k.begin() + from, kDepth, k_cache.begin() + to);
          std::copy_n(v_rows.begin() + from, kDepth, v_cache.begin() + to);
        }
      }
    }
    ASSERT_EQ(session.OutputAs<uint16_t>(1), half_bits(k_cache));
    ASSERT_EQ(session.OutputAs<uint16_t>(2), half_bits(v_cache));
  }
}

TEST_F(FloatFusedAttentionGraphTest, SwitchOffLeavesTheComposite) {
  Graph graph;
  LiteRtOpT& op = BuildFusedBlock(&graph);
  EXPECT_TRUE(litert::nvidia::IsTensorRtOpSupported(View(op)));
  auto tracked = litert::nvidia::DescribeTrackedTensorRtOp(View(op));
  EXPECT_STREQ(tracked.kind, litert::nvidia::kFusedSdpaCompositeName);
  EXPECT_EQ(tracked.reject_reason, nullptr);

  SetEnvironment(kSwitch, "0");
  EXPECT_FALSE(litert::nvidia::IsTensorRtOpSupported(View(op)));
  tracked = litert::nvidia::DescribeTrackedTensorRtOp(View(op));
  EXPECT_STREQ(tracked.kind, litert::nvidia::kFusedSdpaCompositeName);
  EXPECT_STREQ(tracked.reject_reason, litert::nvidia::kFloatFusedSdpaMode);
}

TEST_F(FloatFusedAttentionGraphTest, ARingOfPartialTilesIsNotTaken) {
  Graph graph;
  LiteRtOpT& op = BuildFusedBlock(&graph, /*ring=*/kRing + 8);
  EXPECT_FALSE(litert::nvidia::IsTensorRtOpSupported(View(op)));
  const auto tracked = litert::nvidia::DescribeTrackedTensorRtOp(View(op));
  EXPECT_STREQ(tracked.kind, litert::nvidia::kFusedSdpaCompositeName);
  EXPECT_STREQ(tracked.reject_reason,
               litert::nvidia::kFloatFusedSdpaTiledShape);
}

}  // namespace
