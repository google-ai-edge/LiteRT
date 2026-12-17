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

// Qwen 4's sparse-attention block as a graph holds it --
// odml.qsa_indexer_update over the indexer's ring and pool, odml.cache_update
// over the KV caches and odml.sparse_sdpa_transposed reading the updated caches
// with the indexer's selection -- lowered by the graph builder and run step by
// step with every state in place (as LiteRT-LM binds it), against the host
// references of trtllm/qsa_reference.h: decode steps across block boundaries, a
// verify step, right-padded prefill chunks, and state outputs in buffers of
// their own; and the same block over INT8 KV caches, which a plugin writes
// the steps' rows into, in place too, and the attention reads as they are.

#include <algorithm>
#include <array>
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
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/cache_layout.h"
#include "litert/vendors/nvidia/compiler/quant_attention_test_graph.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "litert/vendors/nvidia/tensorrt_logger.h"
#include "NvInfer.h"
#include "litert/vendors/nvidia/trtllm/qsa_reference.h"
#include "litert/vendors/nvidia/trtllm/qsa_sparse_attention.h"
#include "litert/vendors/nvidia/windows_compat.h"
#include "tflite/schema/schema_generated.h"

namespace {

namespace ref = litert::nvidia::qsa_reference;
using litert::nvidia::quant_test::Graph;

// A reduced Qwen 4 attention layer: 8 query heads on 2 KV heads of 128, an
// indexer of 4 heads of 64 with 32 rotary dims, a 256-key cache (64 blocks)
// and 8 blocks per row.
constexpr int kQueryHeads = 8;
constexpr int kKvHeads = 2;
constexpr int kDepth = 128;
constexpr int kIndexHeads = 4;
constexpr int kIndexDim = 64;
constexpr int kRotary = 32;
constexpr int kCacheLen = 256;
constexpr int kBlocks = kCacheLen / 4;
constexpr int kTopk = 8;
constexpr float kIndexScale = 0.125f;
constexpr float kAttentionScale = 0.08838834764f;
// The scales of the KV caches where the block holds them as INT8 tensors
// (symmetric, per tensor): a key is kKeyScale times its byte, a value
// kValueScale times its.
constexpr float kKeyScale = 0.0109f;
constexpr float kValueScale = 0.0173f;

class Random {
 public:
  explicit Random(uint32_t seed) : state_(seed * 2654435761u + 7u) {}
  float Next() {  // [-1, 1)
    state_ = state_ * 1664525u + 1013904223u;
    return static_cast<float>(state_ >> 8) / 8388608.0f - 1.0f;
  }
  std::vector<float> Values(size_t count, float range = 1.0f) {
    std::vector<float> values(count);
    for (auto& value : values) value = Next() * range;
    return values;
  }

 private:
  uint32_t state_;
};

// The values a FLOAT32 graph input has inside the engine (BF16 activations),
// and what an FP16 cache then holds of them.
std::vector<float> AsBf16(std::vector<float> values) {
  for (auto& value : values) {
    value = ref::Bf16BitsToFloat(ref::FloatToBf16Bits(value));
  }
  return values;
}
std::vector<float> AsHalf(std::vector<float> values) {
  for (auto& value : values) value = ref::RoundToHalf(value);
  return values;
}
std::vector<uint16_t> HalfBits(const std::vector<float>& values) {
  std::vector<uint16_t> bits(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    bits[i] = ref::FloatToHalfBits(values[i]);
  }
  return bits;
}
std::vector<float> FromHalfBytes(const std::vector<uint8_t>& bytes) {
  std::vector<float> values(bytes.size() / 2);
  for (size_t i = 0; i < values.size(); ++i) {
    uint16_t bits;
    std::memcpy(&bits, bytes.data() + 2 * i, 2);
    values[i] = ref::HalfBitsToFloat(bits);
  }
  return values;
}
template <typename T>
std::vector<T> FromBytes(const std::vector<uint8_t>& bytes) {
  std::vector<T> values(bytes.size() / sizeof(T));
  std::memcpy(values.data(), bytes.data(), bytes.size());
  return values;
}
// The reals the bytes of an INT8 cache stand for.
std::vector<float> Reals(const std::vector<int8_t>& bytes, float scale) {
  std::vector<float> reals(bytes.size());
  for (size_t i = 0; i < bytes.size(); ++i) {
    reals[i] = static_cast<float>(bytes[i]) * scale;
  }
  return reals;
}
// A real in steps of `scale`, within INT8's range.
float Steps(float value, float scale) {
  return std::min(127.0f, std::max(-128.0f, value / scale));
}

// Restores an environment variable on scope exit.
class ScopedEnvVar {
 public:
  ScopedEnvVar(const char* name, const char* value) : name_(name) {
    if (const char* previous = std::getenv(name); previous != nullptr) {
      had_previous_ = true;
      previous_ = previous;
    }
    if (value == nullptr) {
      unsetenv(name);
    } else {
      setenv(name, value, 1);
    }
  }
  ~ScopedEnvVar() {
    if (had_previous_) {
      setenv(name_.c_str(), previous_.c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }

 private:
  std::string name_;
  bool had_previous_ = false;
  std::string previous_;
};

// Overrides LITERT_NVIDIA_QSA_INT8_DECODE_ROW for tests and restores
// environment lookup on scope exit.
class ScopedQsaInt8DecodeRow {
 public:
  explicit ScopedQsaInt8DecodeRow(int32_t enabled) {
    LiteRtNvidiaSetQsaInt8DecodeRow(enabled);
  }
  ~ScopedQsaInt8DecodeRow() { LiteRtNvidiaSetQsaInt8DecodeRow(-1); }
  ScopedQsaInt8DecodeRow(const ScopedQsaInt8DecodeRow&) = delete;
  ScopedQsaInt8DecodeRow& operator=(const ScopedQsaInt8DecodeRow&) = delete;
};

// Transposes an INT8 value cache from [H, L, D] rows to [H, D, L] columns.
std::vector<int8_t> RowsToColumns(const std::vector<int8_t>& rows) {
  std::vector<int8_t> columns(rows.size());
  for (int h = 0; h < kKvHeads; ++h) {
    for (int l = 0; l < kCacheLen; ++l) {
      for (int d = 0; d < kDepth; ++d) {
        const size_t row =
            (static_cast<size_t>(h) * kCacheLen + l) * kDepth + d;
        const size_t col =
            (static_cast<size_t>(h) * kDepth + d) * kCacheLen + l;
        columns[col] = rows[row];
      }
    }
  }
  return columns;
}

// The block's graph for steps of `tokens` rows. Inputs, in order: q_idx,
// k_idx_new, ring, pool, start_pos, mask, q, k, v, params, k cache, v cache,
// k start, v start. Outputs: attention, topk, ring', pool', k cache',
// v cache'. The KV caches are FLOAT32 tensors, or with `int8` INT8 ones of
// kKeyScale and kValueScale.
struct BlockGraph {
  Graph graph;
  bool int8_caches;
  std::vector<float> norm, cos, sin;

  explicit BlockGraph(int tokens, bool int8 = false) : int8_caches(int8) {
    Random random(1234);
    norm = random.Values(kIndexDim, 0.4f);
    for (auto& w : norm) w += 1.0f;
    cos.resize(kBlocks * kRotary);
    sin.resize(kBlocks * kRotary);
    for (int b = 0; b < kBlocks; ++b) {
      for (int i = 0; i < kRotary; ++i) {
        const double angle =
            4.0 * b * std::pow(10000.0, -(2.0 * (i % (kRotary / 2))) / kRotary);
        cos[b * kRotary + i] = static_cast<float>(std::cos(angle));
        sin[b * kRotary + i] = static_cast<float>(std::sin(angle));
      }
    }
    const auto f32 = kLiteRtElementTypeFloat32;
    const auto i32 = kLiteRtElementTypeInt32;
    const auto cache_type = int8 ? kLiteRtElementTypeInt8 : f32;
    const float k_scale = int8 ? kKeyScale : 0.0f;  // 0: not quantized
    const float v_scale = int8 ? kValueScale : 0.0f;
    auto& q_idx =
        graph.Input("q_idx", f32, {1, tokens, kIndexHeads, kIndexDim});
    auto& k_idx = graph.Input("k_idx_new", f32, {1, tokens, kIndexDim});
    auto& ring = graph.Input("kv_cache_qsa_ring_0", f32, {1, 4, kIndexDim});
    auto& pool =
        graph.Input("kv_cache_qsa_pool_0", f32, {1, kBlocks, kIndexDim});
    auto& start = graph.Input("start_pos", i32, {1});
    auto& mask =
        graph.Input("mask", kLiteRtElementTypeBool, {1, 1, tokens, kCacheLen});
    auto& q = graph.Input("q", f32, {1, kQueryHeads, tokens, kDepth});
    auto& k = graph.Input("k", f32, {1, kKvHeads, tokens, kDepth});
    auto& v = graph.Input("v", f32, {1, kKvHeads, tokens, kDepth});
    auto& params = graph.Input("param_tensor", i32, {1, 1, 1, 7});
    auto& k_cache = graph.Input("kv_cache_k_0", cache_type,
                                {1, kKvHeads, kCacheLen, kDepth}, k_scale);
    auto& v_cache = graph.Input("kv_cache_v_0", cache_type,
                                {1, kKvHeads, kDepth, kCacheLen}, v_scale);
    auto& k_start = graph.Input("k_start", i32, {4});
    auto& v_start = graph.Input("v_start", i32, {4});

    auto& norm_t = FloatConstant("k_norm_weight", {kIndexDim}, norm);
    auto& cos_t = FloatConstant("block_cos", {1, kBlocks, kRotary}, cos);
    auto& sin_t = FloatConstant("block_sin", {1, kBlocks, kRotary}, sin);
    auto& topk = graph.Tensor("topk", i32, {1, tokens, kTopk});
    auto& ring_out =
        graph.Tensor("kv_cache_qsa_ring_0_out", f32, {1, 4, kIndexDim});
    auto& pool_out =
        graph.Tensor("kv_cache_qsa_pool_0_out", f32, {1, kBlocks, kIndexDim});
    graph.Composite(
        "odml.qsa_indexer_update",
        [](flexbuffers::Builder* attributes) {
          attributes->Int("block_topk", kTopk);
          attributes->Int("compress_ratio", 4);
          attributes->Float("rms_norm_eps", 1e-6f);
          attributes->Float("scale", kIndexScale);
        },
        {&q_idx, &k_idx, &ring, &pool, &norm_t, &cos_t, &sin_t, &start, &mask},
        {&topk, &ring_out, &pool_out});

    auto& k_out = graph.Tensor("kv_cache_k_0_out", cache_type,
                               {1, kKvHeads, kCacheLen, kDepth}, k_scale);
    auto& v_out = graph.Tensor("kv_cache_v_0_out", cache_type,
                               {1, kKvHeads, kDepth, kCacheLen}, v_scale);
    graph.Composite("odml.cache_update",
                    [](flexbuffers::Builder* attributes) {
                      attributes->Int("cache_size", kCacheLen);
                      attributes->Int("head_size", kDepth);
                      attributes->Int("kv_cache_batch_size", kKvHeads);
                    },
                    {&k, &v, &params, &k_cache, &v_cache, &k_start, &v_start},
                    {&k_out, &v_out});

    auto& attention =
        graph.Tensor("attention", f32, {1, tokens, kQueryHeads, kDepth});
    graph.Composite("odml.sparse_sdpa_transposed",
                    [](flexbuffers::Builder* attributes) {
                      attributes->Int("block_topk", kTopk);
                      attributes->Int("compress_ratio", 4);
                      attributes->Int("k_ts_idx", 2);
                      attributes->Float("scale", kAttentionScale);
                      attributes->Int("v_ts_idx", 3);
                    },
                    {&q, &k_out, &v_out, &topk, &mask}, {&attention});
    for (auto* output :
         {&attention, &topk, &ring_out, &pool_out, &k_out, &v_out}) {
      graph.Output(*output);
    }
  }

  LiteRtTensorT& FloatConstant(const char* name, std::vector<int32_t> dims,
                               const std::vector<float>& values) {
    auto& tensor = graph.Tensor(name, kLiteRtElementTypeFloat32, dims);
    SetWeightsFromUnownedBuffer(
        tensor.Weights(),
        litert::BufferRef<uint8_t>(values.data(), values.size() * 4));
    return tensor;
  }
};

// The engine of a block graph with a device buffer per input and output; the
// outputs of the states that plugins update (the indexer's ring and pool,
// INT8 caches) share their inputs' buffers when `in_place`.
class Session {
 public:
  void Build(BlockGraph* block, int tokens, bool in_place) {
    tokens_ = tokens;
    const litert::compiler::Subgraph subgraph(LrtGetCompilerContext(),
                                              &block->graph.Get());
    for (const auto& op : subgraph.Ops()) {
      EXPECT_TRUE(litert::nvidia::IsTensorRtOpSupported(op))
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
    const size_t f = 4;  // FLOAT32 boundary
    // The engine holds a FLOAT32 cache as FP16, an INT8 one as its bytes.
    const size_t cache = static_cast<size_t>(kKvHeads) * kCacheLen * kDepth *
                         (block->int8_caches ? 1 : 2);
    input_bytes_ = {static_cast<size_t>(tokens) * kIndexHeads * kIndexDim * f,
                    static_cast<size_t>(tokens) * kIndexDim * f,
                    4 * kIndexDim * f,
                    static_cast<size_t>(kBlocks) * kIndexDim * f,
                    4,
                    static_cast<size_t>(tokens) * kCacheLen,
                    static_cast<size_t>(kQueryHeads) * tokens * kDepth * f,
                    static_cast<size_t>(kKvHeads) * tokens * kDepth * f,
                    static_cast<size_t>(kKvHeads) * tokens * kDepth * f,
                    7 * 4,
                    cache,
                    cache,
                    16,
                    16};
    output_bytes_ = {static_cast<size_t>(tokens) * kQueryHeads * kDepth * f,
                     static_cast<size_t>(tokens) * kTopk * 4,
                     input_bytes_[2],
                     input_bytes_[3],
                     cache,
                     cache};
    ASSERT_EQ(input_names_.size(), input_bytes_.size());
    ASSERT_EQ(output_names_.size(), output_bytes_.size());
    inputs_.assign(input_bytes_.size(), nullptr);
    outputs_.assign(output_bytes_.size(), nullptr);
    for (size_t i = 0; i < inputs_.size(); ++i) {
      ASSERT_EQ(cudaMalloc(&inputs_[i], input_bytes_[i]), cudaSuccess);
      ASSERT_TRUE(
          context_->setTensorAddress(input_names_[i].c_str(), inputs_[i]));
    }
    // The float KV caches always share their buffers (the engine aliases
    // them). INT8 ones, which a plugin writes, and the indexer's state share
    // theirs when `in_place`, as the runtime binds the outputs that the
    // builder marks as updated in place (CheckLowered).
    if (!block->int8_caches || in_place) {
      outputs_[4] = inputs_[10];
      outputs_[5] = inputs_[11];
    }
    if (in_place) {
      outputs_[2] = inputs_[2];
      outputs_[3] = inputs_[3];
    }
    for (size_t i = 0; i < outputs_.size(); ++i) {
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

  template <typename T>
  void SetInput(int index, const std::vector<T>& host) {
    ASSERT_EQ(host.size() * sizeof(T), input_bytes_[index])
        << input_names_[index];
    ASSERT_EQ(cudaMemcpy(inputs_[index], host.data(), input_bytes_[index],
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
  bool LayersMention(const std::string& text) const {
    return layers_.find(text) != std::string::npos;
  }
  const nvinfer1::ICudaEngine& engine() const { return *engine_; }
  const std::vector<std::string>& input_names() const { return input_names_; }
  const std::vector<std::string>& output_names() const { return output_names_; }

 private:
  int tokens_ = 0;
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

// The block's state on the host, as the engine holds it: FP32 ring and pool,
// and FP16 caches with the values as rows [H][L][D] (k, v) or, for a block
// over INT8 caches, their bytes (k8, v8) — values as rows [H][L][D] by default
// or as columns [H][D][L] when LITERT_NVIDIA_TENSORRT_INT8_VALUE_CACHE_ROWS=0.
struct State {
  std::vector<float> ring, pool, k, v;
  std::vector<int8_t> k8, v8;
};

// The INT8 caches after a step wrote the `tokens` rows `k` and `v` at
// `start`: the rows in steps of the caches' scales and kept in range, to
// within a step (the cache write's own tests hold its rounding), every other
// byte as it was. `state` takes the engine's bytes.
void CheckInt8Caches(Session& session, State& state,
                     const std::vector<float>& k, const std::vector<float>& v,
                     int tokens, int start, bool value_columns = false) {
  const auto k_cache = FromBytes<int8_t>(session.Output(4));
  const auto v_cache = FromBytes<int8_t>(session.Output(5));
  ASSERT_EQ(k_cache.size(), state.k8.size());
  ASSERT_EQ(v_cache.size(), state.v8.size());
  std::vector<int8_t> k_rest = k_cache;
  std::vector<int8_t> v_rest = v_cache;
  for (int h = 0; h < kKvHeads; ++h) {
    for (int t = 0; t < tokens; ++t) {
      for (int d = 0; d < kDepth; ++d) {
        const size_t row =
            (static_cast<size_t>(h) * kCacheLen + start + t) * kDepth + d;
        const size_t column =
            (static_cast<size_t>(h) * kDepth + d) * kCacheLen + start + t;
        const size_t value_index = value_columns ? column : row;
        const size_t from = (static_cast<size_t>(h) * tokens + t) * kDepth + d;
        ASSERT_NEAR(k_cache[row], Steps(k[from], kKeyScale), 1.0f)
            << "key " << row;
        ASSERT_NEAR(v_cache[value_index], Steps(v[from], kValueScale), 1.0f)
            << "value " << value_index;
        k_rest[row] = state.k8[row];
        v_rest[value_index] = state.v8[value_index];
      }
    }
  }
  ASSERT_TRUE(k_rest == state.k8) << "keys of other rows changed";
  ASSERT_TRUE(v_rest == state.v8) << "values of other rows changed";
  state.k8 = k_cache;
  state.v8 = v_cache;
}

// One step of `tokens` rows at `start` of which the first `valid` are real,
// run on the engine and the references, compared, the state carried on.
void Step(Session& session, BlockGraph& block, State& state, int tokens,
          int start, int valid, uint32_t seed,
          bool int8_value_columns = false) {
  SCOPED_TRACE(::testing::Message() << "tokens=" << tokens << " start=" << start
                                    << " valid=" << valid);
  Random random(seed);
  const auto q_idx =
      random.Values(static_cast<size_t>(tokens) * kIndexHeads * kIndexDim);
  const auto k_idx = random.Values(static_cast<size_t>(tokens) * kIndexDim);
  const auto q =
      random.Values(static_cast<size_t>(kQueryHeads) * tokens * kDepth);
  const auto k = random.Values(static_cast<size_t>(kKvHeads) * tokens * kDepth);
  const auto v = random.Values(static_cast<size_t>(kKvHeads) * tokens * kDepth);
  // LiteRT-LM's causal mask; padded rows see nothing.
  std::vector<uint8_t> mask(static_cast<size_t>(tokens) * kCacheLen, 0);
  for (int t = 0; t < valid; ++t) {
    for (int c = 0; c <= start + t; ++c) mask[t * kCacheLen + c] = 1;
  }
  session.SetInput(0, q_idx);
  session.SetInput(1, k_idx);
  session.SetInput(2, state.ring);
  session.SetInput(3, state.pool);
  session.SetInput(4, std::vector<int32_t>{start});
  session.SetInput(5, mask);
  session.SetInput(6, q);
  session.SetInput(7, k);
  session.SetInput(8, v);
  session.SetInput(9,
                   std::vector<int32_t>{start, start + tokens, 0, 0, 0, 0, 0});
  if (block.int8_caches) {
    session.SetInput(10, state.k8);
    session.SetInput(11, state.v8);
  } else {
    session.SetInput(10, HalfBits(state.k));
    session.SetInput(11, HalfBits(state.v));
  }
  session.SetInput(12, std::vector<int32_t>{0, 0, start, 0});
  session.SetInput(13, std::vector<int32_t>{0, 0, 0, start});
  ASSERT_NO_FATAL_FAILURE(session.Run());

  // The indexer on the values the engine holds (BF16 activations).
  ref::IndexerShape shape;
  shape.rows = tokens;
  shape.index_heads = kIndexHeads;
  shape.index_dim = kIndexDim;
  shape.rotary_dim = kRotary;
  shape.max_blocks = kBlocks;
  shape.block_topk = kTopk;
  shape.mask_len = kCacheLen;
  shape.scale = kIndexScale;
  const auto q_idx_held = AsBf16(q_idx);
  const auto k_idx_held = AsBf16(k_idx);
  ref::Mask view;
  view.bools = mask.data();
  view.len = kCacheLen;
  ref::IndexerUpdate(shape, q_idx_held, k_idx_held, state.ring, state.pool,
                     block.norm, block.cos, block.sin, start, view);
  const auto ring = FromBytes<float>(session.Output(2));
  const auto pool = FromBytes<float>(session.Output(3));
  for (size_t i = 0; i < ring.size(); ++i) {
    ASSERT_NEAR(ring[i], state.ring[i], 1e-6f) << "ring " << i;
  }
  for (size_t i = 0; i < pool.size(); ++i) {
    ASSERT_NEAR(pool[i], state.pool[i], 2e-5f * (1.0f + std::fabs(pool[i])))
        << "pool " << i;
  }
  // The engine's selection against the scores of its own pool.
  const auto topk = FromBytes<int32_t>(session.Output(1));
  const auto scored = ref::IndexerScores(shape, q_idx_held, pool, start, view);
  for (int t = 0; t < tokens; ++t) {
    std::string why;
    EXPECT_TRUE(ref::IsTopk(scored.scores.data() + t * scored.bound,
                            scored.bound, topk.data() + t * kTopk, kTopk, 2e-5,
                            &why))
        << "row " << t << ": " << why;
  }
  state.ring = ring;
  state.pool = pool;

  // The caches: the step's rows written at start (FP16 of the BF16 values,
  // or those values quantized into INT8 caches), and the reals the attention
  // then reads.
  std::vector<float> keys, values;
  if (block.int8_caches) {
    ASSERT_NO_FATAL_FAILURE(CheckInt8Caches(session, state, AsBf16(k),
                                            AsBf16(v), tokens, start,
                                            int8_value_columns));
    keys = Reals(state.k8, kKeyScale);
    values = Reals(state.v8, kValueScale);
  } else {
    const auto k_held = AsHalf(AsBf16(k));
    const auto v_held = AsHalf(AsBf16(v));
    for (int h = 0; h < kKvHeads; ++h) {
      for (int t = 0; t < tokens; ++t) {
        for (int d = 0; d < kDepth; ++d) {
          const size_t row =
              (static_cast<size_t>(h) * kCacheLen + start + t) * kDepth + d;
          const size_t from =
              (static_cast<size_t>(h) * tokens + t) * kDepth + d;
          state.k[row] = k_held[from];
          state.v[row] = v_held[from];
        }
      }
    }
    const auto k_cache = FromHalfBytes(session.Output(4));
    const auto v_cache = FromHalfBytes(session.Output(5));
    ASSERT_EQ(k_cache, state.k);
    ASSERT_EQ(v_cache, state.v);
    keys = state.k;
    values = state.v;
  }

  // The attention over the engine's selection.
  ref::AttentionShape attention;
  attention.rows = tokens;
  attention.q_heads = kQueryHeads;
  attention.kv_heads = kKvHeads;
  attention.head_dim = kDepth;
  attention.cache_len = kCacheLen;
  attention.block_topk = kTopk;
  attention.scale = kAttentionScale;
  attention.value_columns = block.int8_caches && int8_value_columns;
  const auto want = ref::SparseAttention(
      attention, AsBf16(q), keys, values, topk,
      [&](int row, int token) { return mask[row * kCacheLen + token] != 0; });
  const auto got = FromBytes<float>(session.Output(0));
  ASSERT_EQ(got.size(), want.size());
  for (size_t i = 0; i < got.size(); ++i) {
    ASSERT_NEAR(got[i], want[i], 1e-2f * (1.0f + std::fabs(want[i])))
        << "attention " << i;
  }
}

State RandomState(uint32_t seed) {
  Random random(seed);
  State state;
  state.ring = random.Values(4 * kIndexDim);
  state.pool = random.Values(static_cast<size_t>(kBlocks) * kIndexDim);
  state.k =
      AsHalf(random.Values(static_cast<size_t>(kKvHeads) * kCacheLen * kDepth));
  state.v =
      AsHalf(random.Values(static_cast<size_t>(kKvHeads) * kCacheLen * kDepth));
  // The caches of a block over INT8 ones: bytes of the whole range.
  for (auto* cache : {&state.k8, &state.v8}) {
    for (float value : random.Values(state.k.size())) {
      cache->push_back(static_cast<int8_t>(std::floor(value * 128.0f)));
    }
  }
  return state;
}

void CheckLowered(const Session& session, bool int8_caches = false,
                  bool int8_value_columns = false) {
  EXPECT_TRUE(session.LayersMention("cuda_qsa_indexer"));
  EXPECT_TRUE(session.LayersMention("cuda_qsa_attention"));
  // The value cache is held as rows [1, H, L, D] by default (or as the model's
  // [1, H, D, L] columns when INT8 value rows are disabled), and the composites
  // leave no top-k of their decompositions behind.
  const bool value_columns = int8_caches && int8_value_columns;
  const char* value_name = session.input_names()[11].c_str();
  const nvinfer1::Dims value = session.engine().getTensorShape(value_name);
  ASSERT_EQ(value.nbDims, 4);
  EXPECT_EQ(value.d[2], value_columns ? kDepth : kCacheLen);
  EXPECT_EQ(value.d[3], value_columns ? kCacheLen : kDepth);
  EXPECT_EQ(litert::nvidia::IsTransposedValueCacheTensor(value_name),
            !value_columns)
      << value_name;
  if (int8_caches) {
    EXPECT_EQ(session.engine().getTensorDataType(value_name),
              nvinfer1::DataType::kINT8);
    EXPECT_TRUE(session.LayersMention("int8_cache_write"));
  }
  EXPECT_FALSE(session.LayersMention("TopK"));
  // The outputs that a plugin writes over an input name that input for the
  // runtime: the ring and the pool (inputs 2 and 3), and INT8 caches (inputs
  // 10 and 11), which the engine does not alias. Float caches are the
  // engine's own aliases and carry no mark, nor do the block's results.
  // A transposed INT8 value cache output carries both the layout suffix and
  // the in-place mark.
  const auto& outputs = session.output_names();
  ASSERT_EQ(outputs.size(), 6u);
  EXPECT_EQ(litert::nvidia::IsTransposedValueCacheTensor(outputs[5]),
            !value_columns)
      << outputs[5];
  const int marks[6] = {
      -1, -1, 2, 3, int8_caches ? 10 : -1, int8_caches ? 11 : -1};
  for (int i = 0; i < 6; ++i) {
    EXPECT_EQ(litert::nvidia::InPlaceStateInput(outputs[i]), marks[i])
        << outputs[i];
    if (marks[i] >= 0) {
      EXPECT_EQ(session.engine().getAliasedInputTensor(outputs[i].c_str()),
                nullptr)
          << outputs[i];
    }
  }
}

TEST(QsaGraphTest, DecodeStepsAcrossBlockBoundaries) {
  BlockGraph block(/*tokens=*/1);
  Session session;
  ASSERT_NO_FATAL_FAILURE(session.Build(&block, 1, /*in_place=*/true));
  CheckLowered(session);
  State state = RandomState(1);
  // Positions 101..110 complete blocks 25 and 26; 26 blocks and more compete
  // for 8 places.
  for (int start = 101; start <= 110; ++start) {
    ASSERT_NO_FATAL_FAILURE(
        Step(session, block, state, 1, start, 1, 100 + start));
  }
}

TEST(QsaGraphTest, VerifyStepAndStateInBuffersOfItsOwn) {
  BlockGraph block(/*tokens=*/4);
  for (bool in_place : {true, false}) {
    Session session;
    ASSERT_NO_FATAL_FAILURE(session.Build(&block, 4, in_place));
    State state = RandomState(2);
    ASSERT_NO_FATAL_FAILURE(Step(session, block, state, 4, 61, 4, 3));
    ASSERT_NO_FATAL_FAILURE(Step(session, block, state, 4, 65, 4, 4));
  }
}

TEST(QsaGraphTest, RightPaddedPrefillChunks) {
  BlockGraph block(/*tokens=*/16);
  Session session;
  ASSERT_NO_FATAL_FAILURE(session.Build(&block, 16, /*in_place=*/true));
  CheckLowered(session);
  State state = RandomState(5);
  std::fill(state.ring.begin(), state.ring.end(), 0.0f);
  // Chunks of a 45-token prompt: two full ones (no selection yet, then 8
  // blocks for 8 places) and a padded third (13 real rows) with selection.
  ASSERT_NO_FATAL_FAILURE(Step(session, block, state, 16, 0, 16, 6));
  ASSERT_NO_FATAL_FAILURE(Step(session, block, state, 16, 16, 16, 7));
  ASSERT_NO_FATAL_FAILURE(Step(session, block, state, 16, 32, 13, 8));
}

// The block over INT8 KV caches, as a model that quantizes them holds it:
// the cache write plugin puts the step's rows into the caches and the
// attention reads the updated caches as they are. No engine aliases a cache
// a plugin writes: the runtime binds each cache's output to its input's
// buffer, and the plugin writes the rows there.
TEST(QsaGraphTest, Int8CachesDecodeStepsAcrossBlockBoundaries) {
  BlockGraph block(/*tokens=*/1, /*int8=*/true);
  Session session;
  ASSERT_NO_FATAL_FAILURE(session.Build(&block, 1, /*in_place=*/true));
  CheckLowered(session, /*int8_caches=*/true);
  State state = RandomState(11);
  for (int start = 101; start <= 110; ++start) {
    ASSERT_NO_FATAL_FAILURE(
        Step(session, block, state, 1, start, 1, 300 + start));
  }
}

// A verify step, with the states in place and in output buffers of their
// own (the plugin then copies a cache before it writes the rows).
TEST(QsaGraphTest, Int8CachesVerifyStepAndStateInBuffersOfItsOwn) {
  BlockGraph block(/*tokens=*/4, /*int8=*/true);
  for (bool in_place : {true, false}) {
    SCOPED_TRACE(in_place ? "in place" : "buffers of its own");
    Session session;
    ASSERT_NO_FATAL_FAILURE(session.Build(&block, 4, in_place));
    CheckLowered(session, /*int8_caches=*/true);
    State state = RandomState(12);
    ASSERT_NO_FATAL_FAILURE(Step(session, block, state, 4, 61, 4, 13));
    ASSERT_NO_FATAL_FAILURE(Step(session, block, state, 4, 65, 4, 14));
  }
}

TEST(QsaGraphTest, Int8CachesRightPaddedPrefillChunks) {
  BlockGraph block(/*tokens=*/16, /*int8=*/true);
  Session session;
  ASSERT_NO_FATAL_FAILURE(session.Build(&block, 16, /*in_place=*/true));
  CheckLowered(session, /*int8_caches=*/true);
  State state = RandomState(15);
  std::fill(state.ring.begin(), state.ring.end(), 0.0f);
  ASSERT_NO_FATAL_FAILURE(Step(session, block, state, 16, 0, 16, 16));
  ASSERT_NO_FATAL_FAILURE(Step(session, block, state, 16, 16, 16, 17));
  ASSERT_NO_FATAL_FAILURE(Step(session, block, state, 16, 32, 13, 18));
}

// Holding INT8 value caches as rows [1, H, L, D] changes only the physical
// cache layout: every output is bit-for-bit identical to holding them as
// columns (LITERT_NVIDIA_TENSORRT_INT8_VALUE_CACHE_ROWS=0), and the written
// value cache bytes are the exact transpose of the column layout.
TEST(QsaGraphTest, Int8CachesRowsMatchColumnsBitForBit) {
  struct Scenario {
    int tokens;
    bool in_place;
    uint32_t state_seed;
    std::vector<std::pair<int, int>> steps;  // (start, valid)
  };
  const std::vector<Scenario> scenarios = {
      {1, true, 21, {{101, 1}, {102, 1}, {103, 1}, {104, 1}, {105, 1}}},
      {4, false, 22, {{61, 4}, {65, 4}}},
      {16, true, 23, {{0, 16}, {16, 16}, {32, 13}}},
  };
  for (const Scenario& scenario : scenarios) {
    SCOPED_TRACE(::testing::Message() << "tokens=" << scenario.tokens
                                      << " in_place=" << scenario.in_place);
    BlockGraph block(scenario.tokens, /*int8=*/true);
    Session rows_session;
    {
      ScopedEnvVar env("LITERT_NVIDIA_TENSORRT_INT8_VALUE_CACHE_ROWS", nullptr);
      ScopedEnvVar tiled("LITERT_NVIDIA_QSA_INT8_TILED", "0");
      ASSERT_NO_FATAL_FAILURE(
          rows_session.Build(&block, scenario.tokens, scenario.in_place));
    }
    CheckLowered(rows_session, /*int8_caches=*/true,
                 /*int8_value_columns=*/false);
    Session cols_session;
    {
      ScopedEnvVar env("LITERT_NVIDIA_TENSORRT_INT8_VALUE_CACHE_ROWS", "0");
      ASSERT_NO_FATAL_FAILURE(
          cols_session.Build(&block, scenario.tokens, scenario.in_place));
    }
    CheckLowered(cols_session, /*int8_caches=*/true,
                 /*int8_value_columns=*/true);

    State rows_state = RandomState(scenario.state_seed);
    if (scenario.tokens == 16) {
      std::fill(rows_state.ring.begin(), rows_state.ring.end(), 0.0f);
    }
    State cols_state = rows_state;
    cols_state.v8 = RowsToColumns(rows_state.v8);
    uint32_t step_seed = 400 + scenario.state_seed * 10;
    for (const auto& [start, valid] : scenario.steps) {
      ++step_seed;
      ASSERT_NO_FATAL_FAILURE(Step(rows_session, block, rows_state,
                                   scenario.tokens, start, valid, step_seed,
                                   /*int8_value_columns=*/false));
      ASSERT_NO_FATAL_FAILURE(Step(cols_session, block, cols_state,
                                   scenario.tokens, start, valid, step_seed,
                                   /*int8_value_columns=*/true));
      for (int out = 0; out < 5; ++out) {
        EXPECT_EQ(rows_session.Output(out), cols_session.Output(out))
            << "output " << out << " start " << start;
      }
      EXPECT_EQ(RowsToColumns(rows_state.v8), cols_state.v8)
          << "value cache start " << start;
    }
  }
}

// LITERT_NVIDIA_TENSORRT_VALUE_CACHE_LAYOUT=native keeps INT8 value caches as
// columns, and a read-only consumer (such as a drafter sharing a producer's
// transposed INT8 value cache via LiteRtNvidiaReadOnlyValueCacheOptions) reads
// the transposed buffer with bit-identical attention output.
TEST(QsaGraphTest, Int8CachesNativeLayoutAndReadOnlyDrafter) {
  {
    ScopedEnvVar env("LITERT_NVIDIA_TENSORRT_VALUE_CACHE_LAYOUT", "native");
    BlockGraph block(/*tokens=*/1, /*int8=*/true);
    Session session;
    ASSERT_NO_FATAL_FAILURE(session.Build(&block, 1, /*in_place=*/true));
    CheckLowered(session, /*int8_caches=*/true, /*int8_value_columns=*/true);
    State state = RandomState(31);
    ASSERT_NO_FATAL_FAILURE(Step(session, block, state, 1, 101, 1, 501,
                                 /*int8_value_columns=*/true));
  }

  Graph graph;
  const auto f32 = kLiteRtElementTypeFloat32;
  const auto i32 = kLiteRtElementTypeInt32;
  const auto i8 = kLiteRtElementTypeInt8;
  auto& q = graph.Input("q", f32, {1, kQueryHeads, 1, kDepth});
  auto& k_cache = graph.Input("kv_cache_k_0", i8,
                              {1, kKvHeads, kCacheLen, kDepth}, kKeyScale);
  auto& v_cache = graph.Input("kv_cache_v_0", i8,
                              {1, kKvHeads, kDepth, kCacheLen}, kValueScale);
  auto& topk = graph.Input("topk", i32, {1, 1, kTopk});
  auto& mask =
      graph.Input("mask", kLiteRtElementTypeBool, {1, 1, 1, kCacheLen});
  auto& attention = graph.Tensor("attention", f32, {1, 1, kQueryHeads, kDepth});
  graph.Composite("odml.sparse_sdpa_transposed",
                  [](flexbuffers::Builder* attributes) {
                    attributes->Int("block_topk", kTopk);
                    attributes->Int("compress_ratio", 4);
                    attributes->Int("k_ts_idx", 2);
                    attributes->Float("scale", kAttentionScale);
                    attributes->Int("v_ts_idx", 3);
                  },
                  {&q, &k_cache, &v_cache, &topk, &mask}, {&attention});
  graph.Output(attention);

  const litert::compiler::Subgraph subgraph(LrtGetCompilerContext(),
                                            &graph.Get());
  const std::vector<std::string> read_only_v = {"kv_cache_v_0"};
  const std::vector<std::string> shared = {"kv_cache_k_0", "kv_cache_v_0"};
  {
    ScopedEnvVar env("LITERT_NVIDIA_TENSORRT_INT8_VALUE_CACHE_ROWS", "0");
    auto rejected = litert::nvidia::BuildTensorRtEngine(
        subgraph, read_only_v, /*weight_store=*/nullptr, shared);
    EXPECT_FALSE(rejected.HasValue());
  }

  auto rows_built = litert::nvidia::BuildTensorRtEngine(
      subgraph, read_only_v, /*weight_store=*/nullptr, shared);
  ASSERT_TRUE(rows_built.HasValue()) << rows_built.Error().Message();
  auto cols_built = litert::nvidia::BuildTensorRtEngine(
      subgraph, /*read_only_value_cache_inputs=*/{}, /*weight_store=*/nullptr,
      shared);
  ASSERT_TRUE(cols_built.HasValue()) << cols_built.Error().Message();

  EXPECT_TRUE(
      litert::nvidia::IsTransposedValueCacheTensor(rows_built->input_names[2]));
  EXPECT_FALSE(
      litert::nvidia::IsTransposedValueCacheTensor(cols_built->input_names[2]));

  Random random(33);
  const auto q_host = random.Values(static_cast<size_t>(kQueryHeads) * kDepth);
  const State state = RandomState(34);
  const std::vector<int8_t> v_cols = RowsToColumns(state.v8);
  std::vector<int32_t> topk_host(kTopk);
  for (int i = 0; i < kTopk; ++i) topk_host[i] = i * 3;
  std::vector<uint8_t> mask_host(kCacheLen, 0);
  for (int c = 0; c < 120; ++c) mask_host[c] = 1;

  auto run_read_only = [&](const litert::nvidia::TensorRtBuildResult& res,
                           const std::vector<int8_t>& v_host,
                           bool expect_rows) -> std::vector<uint8_t> {
    litert::nvidia::TensorRtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(res.engine.data(), res.engine.size()));
    EXPECT_NE(engine, nullptr);
    const nvinfer1::Dims vd =
        engine->getTensorShape(res.input_names[2].c_str());
    EXPECT_EQ(vd.nbDims, 4);
    EXPECT_EQ(vd.d[2], expect_rows ? kCacheLen : kDepth);
    EXPECT_EQ(vd.d[3], expect_rows ? kDepth : kCacheLen);
    std::unique_ptr<nvinfer1::IExecutionContext> ctx(
        engine->createExecutionContext());
    const std::array<size_t, 5> in_sizes = {
        q_host.size() * sizeof(float), state.k8.size(), v_host.size(),
        topk_host.size() * sizeof(int32_t), mask_host.size()};
    const std::array<const void*, 5> in_data = {q_host.data(), state.k8.data(),
                                                v_host.data(), topk_host.data(),
                                                mask_host.data()};
    std::array<void*, 5> d_in = {};
    void* d_out = nullptr;
    const size_t out_bytes = q_host.size() * sizeof(float);
    for (size_t i = 0; i < 5; ++i) {
      EXPECT_EQ(cudaMalloc(&d_in[i], in_sizes[i]), cudaSuccess);
      EXPECT_EQ(
          cudaMemcpy(d_in[i], in_data[i], in_sizes[i], cudaMemcpyHostToDevice),
          cudaSuccess);
      EXPECT_TRUE(ctx->setTensorAddress(res.input_names[i].c_str(), d_in[i]));
    }
    EXPECT_EQ(cudaMalloc(&d_out, out_bytes), cudaSuccess);
    EXPECT_TRUE(ctx->setTensorAddress(res.output_names[0].c_str(), d_out));
    cudaStream_t stream = nullptr;
    EXPECT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    EXPECT_TRUE(ctx->enqueueV3(stream));
    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    std::vector<uint8_t> out_host(out_bytes);
    EXPECT_EQ(
        cudaMemcpy(out_host.data(), d_out, out_bytes, cudaMemcpyDeviceToHost),
        cudaSuccess);
    cudaStreamDestroy(stream);
    cudaFree(d_out);
    for (void* p : d_in) cudaFree(p);
    return out_host;
  };

  {
    ScopedQsaInt8DecodeRow row_off(0);
    const std::vector<uint8_t> rows_out =
        run_read_only(*rows_built, state.v8, /*expect_rows=*/true);
    const std::vector<uint8_t> cols_out =
        run_read_only(*cols_built, v_cols, /*expect_rows=*/false);
    EXPECT_EQ(rows_out, cols_out);
  }
}

// LITERT_NVIDIA_QSA_INT8_TILED (unset / 2 = high-precision split-weight tiled,
// 1 = single-pass FP16 tiled, 0 = CUDA-core FP32) routes multi-row INT8 sparse
// attention over row-major caches through the selected path while leaving
// caches/indexer outputs bit-identical across modes. With
// LITERT_NVIDIA_QSA_INT8_DECODE_ROW=0, single-row decode outputs are also
// bit-identical; with =1, tiled decode matches =0 within tight float
// tolerance while state outputs stay bit-identical.
TEST(QsaGraphTest, Int8TiledPrefillAndBitIdenticalDecode) {
  {
    BlockGraph block(/*tokens=*/1, /*int8=*/true);
    Session high_session, fast_session, off_session;
    {
      ScopedEnvVar tiled("LITERT_NVIDIA_QSA_INT8_TILED", nullptr);
      ASSERT_NO_FATAL_FAILURE(high_session.Build(&block, 1, /*in_place=*/true));
    }
    {
      ScopedEnvVar tiled("LITERT_NVIDIA_QSA_INT8_TILED", "1");
      ASSERT_NO_FATAL_FAILURE(fast_session.Build(&block, 1, /*in_place=*/true));
    }
    {
      ScopedEnvVar tiled("LITERT_NVIDIA_QSA_INT8_TILED", "0");
      ASSERT_NO_FATAL_FAILURE(off_session.Build(&block, 1, /*in_place=*/true));
    }
    CheckLowered(high_session, /*int8_caches=*/true,
                 /*int8_value_columns=*/false);
    CheckLowered(fast_session, /*int8_caches=*/true,
                 /*int8_value_columns=*/false);
    CheckLowered(off_session, /*int8_caches=*/true,
                 /*int8_value_columns=*/false);
    // Single-row decode (LITERT_NVIDIA_QSA_INT8_DECODE_ROW=0): bit-for-bit
    // identical across unset (=2), "1", and "0".
    {
      ScopedQsaInt8DecodeRow row_off(0);
      State high_state = RandomState(41);
      State fast_state = high_state;
      State off_state = high_state;
      for (int start = 101; start <= 110; ++start) {
        ASSERT_NO_FATAL_FAILURE(
            Step(high_session, block, high_state, 1, start, 1, 600 + start));
        ASSERT_NO_FATAL_FAILURE(
            Step(fast_session, block, fast_state, 1, start, 1, 600 + start));
        ASSERT_NO_FATAL_FAILURE(
            Step(off_session, block, off_state, 1, start, 1, 600 + start));
        for (int out = 0; out < 6; ++out) {
          EXPECT_EQ(high_session.Output(out), off_session.Output(out))
              << "decode high output " << out << " start " << start;
          EXPECT_EQ(fast_session.Output(out), off_session.Output(out))
              << "decode fast output " << out << " start " << start;
        }
      }
    }
    // Single-row decode (LITERT_NVIDIA_QSA_INT8_DECODE_ROW=1): state outputs
    // 1..5 stay bit-identical while quantized decode attention matches =0
    // within tight float tolerance.
    {
      ScopedQsaInt8DecodeRow row_on(1);
      State high_state = RandomState(43);
      State fast_state = high_state;
      State off_state = high_state;
      for (int start = 101; start <= 110; ++start) {
        ASSERT_NO_FATAL_FAILURE(
            Step(high_session, block, high_state, 1, start, 1, 800 + start));
        ASSERT_NO_FATAL_FAILURE(
            Step(fast_session, block, fast_state, 1, start, 1, 800 + start));
        ASSERT_NO_FATAL_FAILURE(
            Step(off_session, block, off_state, 1, start, 1, 800 + start));
        for (int out = 1; out < 6; ++out) {
          EXPECT_EQ(high_session.Output(out), off_session.Output(out))
              << "decode row-on high output " << out << " start " << start;
          EXPECT_EQ(fast_session.Output(out), off_session.Output(out))
              << "decode row-on fast output " << out << " start " << start;
        }
        const auto high_attn = FromBytes<float>(high_session.Output(0));
        const auto fast_attn = FromBytes<float>(fast_session.Output(0));
        const auto off_attn = FromBytes<float>(off_session.Output(0));
        ASSERT_EQ(high_attn.size(), off_attn.size());
        ASSERT_EQ(fast_attn.size(), off_attn.size());
        double high_err_sq = 0.0;
        double fast_err_sq = 0.0;
        double ref_sq = 0.0;
        for (size_t i = 0; i < off_attn.size(); ++i) {
          const float tol = 1e-2f * (1.0f + std::fabs(off_attn[i]));
          EXPECT_NEAR(high_attn[i], off_attn[i], tol)
              << "decode row-on high attn " << i << " start " << start;
          EXPECT_NEAR(fast_attn[i], off_attn[i], tol)
              << "decode row-on fast attn " << i << " start " << start;
          const double dh = static_cast<double>(high_attn[i]) -
                            static_cast<double>(off_attn[i]);
          const double df = static_cast<double>(fast_attn[i]) -
                            static_cast<double>(off_attn[i]);
          const double ov = static_cast<double>(off_attn[i]);
          high_err_sq += dh * dh;
          fast_err_sq += df * df;
          ref_sq += ov * ov;
        }
        const double denom = std::sqrt(ref_sq);
        const double high_rel_rms = ref_sq > 0.0
                                        ? std::sqrt(high_err_sq) / denom
                                        : std::sqrt(high_err_sq);
        const double fast_rel_rms = ref_sq > 0.0
                                        ? std::sqrt(fast_err_sq) / denom
                                        : std::sqrt(fast_err_sq);
        EXPECT_LT(high_rel_rms, 1e-3) << "start " << start;
        EXPECT_LT(fast_rel_rms, 1e-3) << "start " << start;
      }
    }
  }

  // Prefill (tokens = 16, including a right-padded chunk): caches and indexer
  // outputs stay bit-identical across unset (=2), "1", and "0"; default (=2)
  // matches "0" much more tightly in relative RMS than "1" (with individual
  // BF16-rounded elements within 1 BF16 ULP).
  {
    BlockGraph block(/*tokens=*/16, /*int8=*/true);
    Session high_session, fast_session, off_session;
    {
      ScopedEnvVar tiled("LITERT_NVIDIA_QSA_INT8_TILED", nullptr);
      ASSERT_NO_FATAL_FAILURE(
          high_session.Build(&block, 16, /*in_place=*/true));
    }
    {
      ScopedEnvVar tiled("LITERT_NVIDIA_QSA_INT8_TILED", "1");
      ASSERT_NO_FATAL_FAILURE(
          fast_session.Build(&block, 16, /*in_place=*/true));
    }
    {
      ScopedEnvVar tiled("LITERT_NVIDIA_QSA_INT8_TILED", "0");
      ASSERT_NO_FATAL_FAILURE(off_session.Build(&block, 16, /*in_place=*/true));
    }
    CheckLowered(high_session, /*int8_caches=*/true,
                 /*int8_value_columns=*/false);
    CheckLowered(fast_session, /*int8_caches=*/true,
                 /*int8_value_columns=*/false);
    CheckLowered(off_session, /*int8_caches=*/true,
                 /*int8_value_columns=*/false);
    State high_state = RandomState(42);
    std::fill(high_state.ring.begin(), high_state.ring.end(), 0.0f);
    State fast_state = high_state;
    State off_state = high_state;
    const std::vector<std::pair<int, int>> chunks = {
        {0, 16}, {16, 16}, {32, 13}};
    uint32_t seed = 700;
    for (const auto& [start, valid] : chunks) {
      ++seed;
      ASSERT_NO_FATAL_FAILURE(
          Step(high_session, block, high_state, 16, start, valid, seed));
      ASSERT_NO_FATAL_FAILURE(
          Step(fast_session, block, fast_state, 16, start, valid, seed));
      ASSERT_NO_FATAL_FAILURE(
          Step(off_session, block, off_state, 16, start, valid, seed));
      for (int out = 1; out < 6; ++out) {
        EXPECT_EQ(high_session.Output(out), off_session.Output(out))
            << "prefill high output " << out << " start " << start;
        EXPECT_EQ(fast_session.Output(out), off_session.Output(out))
            << "prefill fast output " << out << " start " << start;
      }
      const auto high_attn = FromBytes<float>(high_session.Output(0));
      const auto fast_attn = FromBytes<float>(fast_session.Output(0));
      const auto off_attn = FromBytes<float>(off_session.Output(0));
      ASSERT_EQ(high_attn.size(), off_attn.size());
      ASSERT_EQ(fast_attn.size(), off_attn.size());
      double high_err_sq = 0.0;
      double fast_err_sq = 0.0;
      double ref_sq = 0.0;
      for (size_t i = 0; i < off_attn.size(); ++i) {
        EXPECT_NEAR(fast_attn[i], off_attn[i],
                    1e-2f * (1.0f + std::fabs(off_attn[i])))
            << "prefill fast attn " << i << " start " << start;
        EXPECT_NEAR(high_attn[i], off_attn[i],
                    1e-2f * (1.0f + std::fabs(off_attn[i])))
            << "prefill high attn " << i << " start " << start;
        const double dh = static_cast<double>(high_attn[i]) -
                          static_cast<double>(off_attn[i]);
        const double df = static_cast<double>(fast_attn[i]) -
                          static_cast<double>(off_attn[i]);
        high_err_sq += dh * dh;
        fast_err_sq += df * df;
        ref_sq +=
            static_cast<double>(off_attn[i]) * static_cast<double>(off_attn[i]);
      }
      const double high_rel_rms = ref_sq > 0.0 ? std::sqrt(high_err_sq / ref_sq)
                                               : std::sqrt(high_err_sq);
      const double fast_rel_rms = ref_sq > 0.0 ? std::sqrt(fast_err_sq / ref_sq)
                                               : std::sqrt(fast_err_sq);
      EXPECT_LT(high_rel_rms, 5e-4) << "start " << start;
      EXPECT_LE(high_rel_rms, fast_rel_rms) << "start " << start;
    }
  }
}

TEST(QsaGraphTest, MaskIntervalsMatchesDirectMaskBitForBit) {
  for (const int tokens : {1, 16}) {
    BlockGraph block(tokens, /*int8=*/true);
    Session on_session, off_session;
    {
      ScopedEnvVar intervals("LITERT_NVIDIA_QSA_MASK_INTERVALS", "1");
      ASSERT_NO_FATAL_FAILURE(
          on_session.Build(&block, tokens, /*in_place=*/true));
    }
    {
      ScopedEnvVar intervals("LITERT_NVIDIA_QSA_MASK_INTERVALS", "0");
      ASSERT_NO_FATAL_FAILURE(
          off_session.Build(&block, tokens, /*in_place=*/true));
    }
    CheckLowered(on_session, /*int8_caches=*/true,
                 /*int8_value_columns=*/false);
    CheckLowered(off_session, /*int8_caches=*/true,
                 /*int8_value_columns=*/false);
    // One memoized mask-rows summary shared by indexer and attention when on,
    // none when off.
    EXPECT_TRUE(on_session.LayersMention("cuda_qsa_mask_rows_0"));
    EXPECT_FALSE(on_session.LayersMention("cuda_qsa_mask_rows_1"));
    EXPECT_FALSE(off_session.LayersMention("cuda_qsa_mask_rows_"));

    State on_state = RandomState(88 + tokens);
    std::fill(on_state.ring.begin(), on_state.ring.end(), 0.0f);
    State off_state = on_state;
    const std::vector<std::pair<int, int>> chunks =
        tokens == 1 ? std::vector<std::pair<int, int>>{{0, 1}, {1, 1}, {3, 1}}
                    : std::vector<std::pair<int, int>>{{0, 16}, {16, 13}};
    uint32_t seed = 900 + tokens;
    for (const auto& [start, valid] : chunks) {
      ++seed;
      ASSERT_NO_FATAL_FAILURE(
          Step(on_session, block, on_state, tokens, start, valid, seed));
      ASSERT_NO_FATAL_FAILURE(
          Step(off_session, block, off_state, tokens, start, valid, seed));
      for (int out = 0; out < 6; ++out) {
        EXPECT_EQ(on_session.Output(out), off_session.Output(out))
            << "tokens=" << tokens << " start=" << start << " out=" << out;
      }
    }
  }
}

class ScopedQsaFoldQueryCast {
 public:
  explicit ScopedQsaFoldQueryCast(int32_t enabled) {
    LiteRtNvidiaSetQsaFoldQueryCastForTest(enabled);
  }
  ~ScopedQsaFoldQueryCast() { LiteRtNvidiaSetQsaFoldQueryCastForTest(1); }
  ScopedQsaFoldQueryCast(const ScopedQsaFoldQueryCast&) = delete;
  ScopedQsaFoldQueryCast& operator=(const ScopedQsaFoldQueryCast&) = delete;
};

// A float->float CAST between a BF16 query producer (odml.qkv_norm_rope) and
// odml.sparse_sdpa_transposed is folded into QsaAttentionPlugin, eliminating
// the Cast layer while matching the unfolded graph's output bit for bit.
TEST(QsaGraphTest, FoldsBf16QueryCastIntoQsaAttentionBitForBit) {
  enum class QueryChain {
    kSingleCast,       // qkv_norm_rope -> CAST(cast_target)
    kCastThenReshape,  // qkv_norm_rope -> CAST(cast_target) -> RESHAPE
  };
  struct Scenario {
    const char* name;
    int tokens;
    bool int8_caches;
    LiteRtElementType cast_target;
    const char* fp16_activations_env;
    QueryChain chain;
    nvinfer1::DataType expected_out_dt;
  };
  const std::vector<Scenario> scenarios = {
      {"decode_bf16_to_fp16_int8", 1, true, kLiteRtElementTypeFloat16, "bf16",
       QueryChain::kSingleCast, nvinfer1::DataType::kHALF},
      {"prefill_bf16_to_fp16_int8", 16, true, kLiteRtElementTypeFloat16, "bf16",
       QueryChain::kSingleCast, nvinfer1::DataType::kHALF},
      {"decode_bf16_to_fp32_fp16cache", 1, false, kLiteRtElementTypeFloat32,
       "0", QueryChain::kSingleCast, nvinfer1::DataType::kFLOAT},
      {"prefill_bf16_to_fp32_fp16cache", 16, false, kLiteRtElementTypeFloat32,
       "0", QueryChain::kSingleCast, nvinfer1::DataType::kFLOAT},
      {"prefill_bf16_cast_reshape_int8", 16, true, kLiteRtElementTypeFloat16,
       "bf16", QueryChain::kCastThenReshape, nvinfer1::DataType::kHALF},
  };

  for (const Scenario& sc : scenarios) {
    SCOPED_TRACE(sc.name);
    ScopedEnvVar fp16_env("LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS",
                          sc.fp16_activations_env);

    Graph graph;
    const auto f32 = kLiteRtElementTypeFloat32;
    const auto i32 = kLiteRtElementTypeInt32;
    const auto cache_elem = sc.int8_caches ? kLiteRtElementTypeInt8 : f32;
    const float k_scale = sc.int8_caches ? kKeyScale : 0.0f;
    const float v_scale = sc.int8_caches ? kValueScale : 0.0f;
    const int qkv_width = (kQueryHeads + 2 * kKvHeads) * kDepth;

    auto& x = graph.Input("x", f32, {1, sc.tokens, qkv_width});
    auto& positions = graph.Input("positions", i32, {sc.tokens});
    auto& k_cache = graph.Input("kv_cache_k_0", cache_elem,
                                {1, kKvHeads, kCacheLen, kDepth}, k_scale);
    auto& v_cache = graph.Input("kv_cache_v_0", cache_elem,
                                {1, kKvHeads, kDepth, kCacheLen}, v_scale);
    auto& topk = graph.Input("topk", i32, {1, sc.tokens, kTopk});
    auto& mask = graph.Input("mask", kLiteRtElementTypeBool,
                             {1, 1, sc.tokens, kCacheLen});

    Random rand_weights(77 + sc.tokens);
    std::vector<float> q_scale_vals = rand_weights.Values(kDepth, 0.5f);
    for (float& w : q_scale_vals) w += 1.0f;
    // Drive a couple of query dims into FP16 subnormal / overflow territory so
    // BF16->FP16 rounding parity is directly checked.
    q_scale_vals[0] = 1e-6f;
    q_scale_vals[1] = 100000.0f;
    std::vector<float> k_scale_vals = rand_weights.Values(kDepth, 0.5f);
    for (float& w : k_scale_vals) w += 1.0f;

    auto& q_scale_t = graph.Tensor("q_scale", f32, {kDepth});
    SetWeightsFromUnownedBuffer(
        q_scale_t.Weights(),
        litert::BufferRef<uint8_t>(q_scale_vals.data(),
                                   q_scale_vals.size() * sizeof(float)));
    auto& k_scale_t = graph.Tensor("k_scale", f32, {kDepth});
    SetWeightsFromUnownedBuffer(
        k_scale_t.Weights(),
        litert::BufferRef<uint8_t>(k_scale_vals.data(),
                                   k_scale_vals.size() * sizeof(float)));

    auto& q_rope =
        graph.Tensor("q_rope", f32, {1, kQueryHeads, sc.tokens, kDepth});
    auto& k_rope =
        graph.Tensor("k_rope", f32, {1, kKvHeads, sc.tokens, kDepth});
    auto& v_rope =
        graph.Tensor("v_rope", f32, {1, kKvHeads, sc.tokens, kDepth});
    graph.Composite("odml.qkv_norm_rope",
                    [](flexbuffers::Builder* attributes) {
                      attributes->Int("num_heads", kQueryHeads);
                      attributes->Int("num_kv_heads", kKvHeads);
                      attributes->Int("head_dim", kDepth);
                      attributes->Bool("has_v_norm", true);
                      attributes->Float("epsilon", 1e-6f);
                      attributes->Float("min_timescale", 1.0f);
                      attributes->Float("max_timescale", 10000.0f);
                      attributes->Float("proportion", 1.0f);
                    },
                    {&x, &positions, &q_scale_t, &k_scale_t},
                    {&q_rope, &k_rope, &v_rope});

    LiteRtTensorT* q_for_sdpa = nullptr;
    if (sc.chain == QueryChain::kSingleCast) {
      auto& q_cast = graph.Tensor("q_cast", sc.cast_target,
                                  {1, kQueryHeads, sc.tokens, kDepth});
      graph.Op(kLiteRtOpCodeTflCast, {&q_rope}, {&q_cast});
      q_for_sdpa = &q_cast;
    } else {
      auto& q_cast = graph.Tensor("q_cast", sc.cast_target,
                                  {1, kQueryHeads, sc.tokens, kDepth});
      graph.Op(kLiteRtOpCodeTflCast, {&q_rope}, {&q_cast});
      const std::array<int32_t, 4> shape_vals = {1, kQueryHeads, sc.tokens,
                                                 kDepth};
      auto& shape_t = graph.Tensor("q_shape", i32, {4});
      SetWeightsFromUnownedBuffer(
          shape_t.Weights(),
          litert::BufferRef<uint8_t>(shape_vals.data(),
                                     shape_vals.size() * sizeof(int32_t)));
      auto& q_reshaped = graph.Tensor("q_reshaped", sc.cast_target,
                                      {1, kQueryHeads, sc.tokens, kDepth});
      graph.Op(kLiteRtOpCodeTflReshape, {&q_cast, &shape_t}, {&q_reshaped});
      q_for_sdpa = &q_reshaped;
    }

    auto& attention = graph.Tensor("attention", sc.cast_target,
                                   {1, sc.tokens, kQueryHeads, kDepth});
    graph.Composite("odml.sparse_sdpa_transposed",
                    [](flexbuffers::Builder* attributes) {
                      attributes->Int("block_topk", kTopk);
                      attributes->Int("compress_ratio", 4);
                      attributes->Int("k_ts_idx", 2);
                      attributes->Float("scale", kAttentionScale);
                      attributes->Int("v_ts_idx", 3);
                    },
                    {q_for_sdpa, &k_cache, &v_cache, &topk, &mask},
                    {&attention});
    graph.Output(attention);

    const litert::compiler::Subgraph subgraph(LrtGetCompilerContext(),
                                              &graph.Get());
    const std::vector<std::string> read_only_v =
        sc.int8_caches ? std::vector<std::string>{"kv_cache_v_0"}
                       : std::vector<std::string>{};
    const std::vector<std::string> shared =
        sc.int8_caches
            ? std::vector<std::string>{"kv_cache_k_0", "kv_cache_v_0"}
            : std::vector<std::string>{};

    auto build_with_fold = [&](int32_t fold) {
      ScopedQsaFoldQueryCast guard(fold);
      return litert::nvidia::BuildTensorRtEngine(
          subgraph, read_only_v, /*weight_store=*/nullptr, shared);
    };
    auto folded_built = build_with_fold(1);
    ASSERT_TRUE(folded_built.HasValue()) << folded_built.Error().Message();
    auto unfolded_built = build_with_fold(0);
    ASSERT_TRUE(unfolded_built.HasValue()) << unfolded_built.Error().Message();

    auto run_engine = [&](const litert::nvidia::TensorRtBuildResult& res,
                          std::string* layers_out,
                          int32_t* nb_layers_out) -> std::vector<uint8_t> {
      litert::nvidia::TensorRtLogger logger;
      std::unique_ptr<nvinfer1::IRuntime> runtime(
          nvinfer1::createInferRuntime(logger));
      std::unique_ptr<nvinfer1::ICudaEngine> engine(
          runtime->deserializeCudaEngine(res.engine.data(), res.engine.size()));
      EXPECT_NE(engine, nullptr);
      *nb_layers_out = engine->getNbLayers();
      EXPECT_EQ(engine->getTensorDataType(res.output_names[0].c_str()),
                sc.expected_out_dt);
      std::unique_ptr<nvinfer1::IEngineInspector> inspector(
          engine->createEngineInspector());
      *layers_out = inspector->getEngineInformation(
          nvinfer1::LayerInformationFormat::kJSON);

      std::unique_ptr<nvinfer1::IExecutionContext> ctx(
          engine->createExecutionContext());
      EXPECT_NE(ctx, nullptr);

      Random random(91 + sc.tokens);
      const std::vector<float> x_host =
          random.Values(static_cast<size_t>(sc.tokens) * qkv_width);
      std::vector<int32_t> pos_host(sc.tokens);
      for (int i = 0; i < sc.tokens; ++i) pos_host[i] = 100 + i;
      const State state = RandomState(92 + sc.tokens);
      std::vector<int32_t> topk_host(static_cast<size_t>(sc.tokens) * kTopk);
      for (int r = 0; r < sc.tokens; ++r) {
        for (int i = 0; i < kTopk; ++i) topk_host[r * kTopk + i] = i * 3 + r;
      }
      std::vector<uint8_t> mask_host(static_cast<size_t>(sc.tokens) * kCacheLen,
                                     0);
      for (int r = 0; r < sc.tokens; ++r) {
        for (int c = 0; c <= 100 + r; ++c) mask_host[r * kCacheLen + c] = 1;
      }
      std::vector<uint16_t> k_fp16, v_fp16;
      const void* k_ptr = state.k8.data();
      const void* v_ptr = state.v8.data();
      size_t cache_bytes = state.k8.size();
      if (!sc.int8_caches) {
        const nvinfer1::DataType cache_dt =
            engine->getTensorDataType(res.input_names[2].c_str());
        if (cache_dt == nvinfer1::DataType::kHALF) {
          k_fp16 = HalfBits(state.k);
          v_fp16 = HalfBits(state.v);
          k_ptr = k_fp16.data();
          v_ptr = v_fp16.data();
          cache_bytes = k_fp16.size() * sizeof(uint16_t);
        } else {
          k_ptr = state.k.data();
          v_ptr = state.v.data();
          cache_bytes = state.k.size() * sizeof(float);
        }
      }

      const std::array<size_t, 6> in_sizes = {
          x_host.size() * sizeof(float),
          pos_host.size() * sizeof(int32_t),
          cache_bytes,
          cache_bytes,
          topk_host.size() * sizeof(int32_t),
          mask_host.size()};
      const std::array<const void*, 6> in_data = {
          x_host.data(), pos_host.data(),  k_ptr,
          v_ptr,         topk_host.data(), mask_host.data()};
      std::array<void*, 6> d_in = {};
      for (size_t i = 0; i < 6; ++i) {
        EXPECT_EQ(cudaMalloc(&d_in[i], in_sizes[i]), cudaSuccess);
        EXPECT_EQ(cudaMemcpy(d_in[i], in_data[i], in_sizes[i],
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
        EXPECT_TRUE(ctx->setTensorAddress(res.input_names[i].c_str(), d_in[i]));
      }
      const size_t elem_bytes =
          sc.expected_out_dt == nvinfer1::DataType::kFLOAT ? 4 : 2;
      const size_t out_bytes =
          static_cast<size_t>(sc.tokens) * kQueryHeads * kDepth * elem_bytes;
      void* d_out = nullptr;
      EXPECT_EQ(cudaMalloc(&d_out, out_bytes), cudaSuccess);
      EXPECT_TRUE(ctx->setTensorAddress(res.output_names[0].c_str(), d_out));
      cudaStream_t stream = nullptr;
      EXPECT_EQ(cudaStreamCreate(&stream), cudaSuccess);
      EXPECT_TRUE(ctx->enqueueV3(stream));
      EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      std::vector<uint8_t> out_host(out_bytes);
      EXPECT_EQ(
          cudaMemcpy(out_host.data(), d_out, out_bytes, cudaMemcpyDeviceToHost),
          cudaSuccess);
      cudaStreamDestroy(stream);
      cudaFree(d_out);
      for (void* ptr : d_in) cudaFree(ptr);
      return out_host;
    };

    std::string folded_layers;
    std::string unfolded_layers;
    int32_t folded_nb_layers = 0;
    int32_t unfolded_nb_layers = 0;
    const std::vector<uint8_t> folded_out =
        run_engine(*folded_built, &folded_layers, &folded_nb_layers);
    const std::vector<uint8_t> unfolded_out =
        run_engine(*unfolded_built, &unfolded_layers, &unfolded_nb_layers);

    EXPECT_NE(folded_layers.find("cuda_qsa_attention"), std::string::npos);
    EXPECT_NE(folded_layers.find("cuda_qkv_norm_rope"), std::string::npos);
    // Folding eliminates the Cast layer between qkv_norm_rope and
    // qsa_attention while keeping bit-identical outputs.
    EXPECT_LT(folded_nb_layers, unfolded_nb_layers)
        << "folded:\n"
        << folded_layers << "\nunfolded:\n"
        << unfolded_layers;
    EXPECT_EQ(folded_out, unfolded_out);
  }
}

// Multi-row odml.qsa_indexer_update sharing kv_cache_idx_ring_k_* with chained
// SELECT_V2 per-row step states: ring_out stays out of place while pool_out
// stays in place, and every per-row ring step matches single-row updates on all
// live slots (and preserves full FP32 mantissa bits for untouched FP32 ring
// slots under BF16 activation mode).
TEST(QsaGraphTest, SharedRingPerRowStepStatesMatchSingleRowSteps) {
  constexpr int kRows = 4;
  for (const bool fp16_ring : {true, false}) {
    SCOPED_TRACE(fp16_ring ? "fp16_ring" : "fp32_ring");
    const LiteRtElementType ring_type =
        fp16_ring ? kLiteRtElementTypeFloat16 : kLiteRtElementTypeFloat32;
    const size_t elem_bytes = fp16_ring ? sizeof(uint16_t) : sizeof(float);

    Random random(fp16_ring ? 20261 : 20262);
    std::vector<float> norm = random.Values(kIndexDim, 0.4f);
    for (float& w : norm) w += 1.0f;
    std::vector<float> cos(kBlocks * kRotary);
    std::vector<float> sin(kBlocks * kRotary);
    for (int b = 0; b < kBlocks; ++b) {
      for (int i = 0; i < kRotary; ++i) {
        const double angle =
            4.0 * b * std::pow(10000.0, -(2.0 * (i % (kRotary / 2))) / kRotary);
        cos[b * kRotary + i] = static_cast<float>(std::cos(angle));
        sin[b * kRotary + i] = static_cast<float>(std::sin(angle));
      }
    }

    Graph graph;
    auto float_const = [&](const char* name, std::vector<int32_t> dims,
                           const std::vector<float>& vals) -> LiteRtTensorT& {
      auto& t = graph.Tensor(name, kLiteRtElementTypeFloat32, std::move(dims));
      SetWeightsFromUnownedBuffer(
          t.Weights(), litert::BufferRef<uint8_t>(vals.data(), vals.size() * 4));
      return t;
    };
    std::vector<int32_t> scalar_storage = {4, 1, 2};
    auto scalar_i32 = [&](const char* name, size_t idx) -> LiteRtTensorT& {
      auto& t = graph.Tensor(name, kLiteRtElementTypeInt32, {});
      SetWeightsFromUnownedBuffer(
          t.Weights(),
          litert::BufferRef<uint8_t>(&scalar_storage[idx], sizeof(int32_t)));
      return t;
    };

    auto& q_idx =
        graph.Input("q_idx", ring_type, {1, kRows, kIndexHeads, kIndexDim});
    auto& k_idx = graph.Input("k_idx_new", ring_type, {1, kRows, kIndexDim});
    auto& ring =
        graph.Input("kv_cache_idx_ring_k_0", ring_type, {1, 4, kIndexDim});
    auto& pool =
        graph.Input("kv_cache_idx_block_k_0", ring_type, {1, kBlocks, kIndexDim});
    auto& start = graph.Input("start_pos", kLiteRtElementTypeInt32, {1});
    auto& mask =
        graph.Input("mask", kLiteRtElementTypeBool, {1, 1, kRows, kCacheLen});

    auto& norm_t = float_const("k_norm_weight", {kIndexDim}, norm);
    auto& cos_t = float_const("block_cos", {1, kBlocks, kRotary}, cos);
    auto& sin_t = float_const("block_sin", {1, kBlocks, kRotary}, sin);

    auto& pos0 =
        graph.Reshape(start, "pos0", kLiteRtElementTypeInt32, {}, 0.0f);
    auto& four = scalar_i32("four", 0);
    auto& slots = graph.Constant("slots", {0, 1, 2, 3});

    LiteRtTensorT* cur = &ring;
    std::vector<LiteRtTensorT*> vsteps;
    for (int t = 0; t + 1 < kRows; ++t) {
      const std::string s = std::to_string(t);
      LiteRtTensorT* pos_t = &pos0;
      if (t > 0) {
        auto& inc = scalar_i32(("inc_" + s).c_str(), static_cast<size_t>(t));
        auto& added =
            graph.Tensor(("pos_" + s).c_str(), kLiteRtElementTypeInt32, {});
        auto& add_op = graph.Op(kLiteRtOpCodeTflAdd, {&pos0, &inc}, {&added});
        tflite::AddOptionsT add_opts;
        add_opts.fused_activation_function =
            tflite::ActivationFunctionType_NONE;
        tflite::BuiltinOptionsUnion u;
        u.Set(std::move(add_opts));
        litert::internal::SetTflOptions(add_op, std::move(u));
        pos_t = &added;
      }
      auto& mod_t =
          graph.Tensor(("mod_" + s).c_str(), kLiteRtElementTypeInt32, {});
      graph.Op(kLiteRtOpCodeTflFloorMod, {pos_t, &four}, {&mod_t});
      auto& eq_t =
          graph.Tensor(("eq_" + s).c_str(), kLiteRtElementTypeBool, {4});
      graph.Op(kLiteRtOpCodeTflEqual, {&mod_t, &slots}, {&eq_t});
      auto& mask_t = graph.Reshape(eq_t, ("slot_mask_" + s).c_str(),
                                   kLiteRtElementTypeBool, {1, 4, 1}, 0.0f);
      auto& k_row =
          graph.Tensor(("k_row_" + s).c_str(), ring_type, {1, 1, kIndexDim});
      graph.Op(kLiteRtOpCodeTflSlice,
               {&k_idx, &graph.Constant(("beg_" + s).c_str(), {0, t, 0}),
                &graph.Constant(("sz_" + s).c_str(), {1, 1, kIndexDim})},
               {&k_row});
      auto& vstep = graph.Tensor(
          ("kv_cache_vstep" + s + "_idx_ring_k_0").c_str(), ring_type,
          {1, 4, kIndexDim});
      graph.Op(kLiteRtOpCodeTflSelectV2, {&mask_t, &k_row, cur}, {&vstep});
      graph.Output(vstep);
      vsteps.push_back(&vstep);
      cur = &vstep;
    }

    auto& topk =
        graph.Tensor("topk", kLiteRtElementTypeInt32, {1, kRows, kTopk});
    auto& ring_out =
        graph.Tensor("kv_cache_idx_ring_k_0_out", ring_type, {1, 4, kIndexDim});
    auto& pool_out = graph.Tensor("kv_cache_idx_block_k_0_out", ring_type,
                                  {1, kBlocks, kIndexDim});
    graph.Composite(
        "odml.qsa_indexer_update",
        [](flexbuffers::Builder* attributes) {
          attributes->Int("block_topk", kTopk);
          attributes->Int("compress_ratio", 4);
          attributes->Float("rms_norm_eps", 1e-6f);
          attributes->Float("scale", kIndexScale);
        },
        {&q_idx, &k_idx, &ring, &pool, &norm_t, &cos_t, &sin_t, &start, &mask},
        {&topk, &ring_out, &pool_out});
    graph.Output(topk);
    graph.Output(ring_out);
    graph.Output(pool_out);

    const litert::compiler::Subgraph subgraph(LrtGetCompilerContext(),
                                              &graph.Get());
    for (const auto& op : subgraph.Ops()) {
      EXPECT_TRUE(litert::nvidia::IsTensorRtOpSupported(op))
          << "op code " << op.Code();
    }
    auto built = litert::nvidia::BuildTensorRtEngine(subgraph);
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    ASSERT_EQ(built->output_names.size(), 6u);
    // Shared ring_out must stay out of place; single-reader pool_out stays in
    // place (input 3).
    EXPECT_EQ(litert::nvidia::InPlaceStateInput(built->output_names[4]), -1)
        << built->output_names[4];
    EXPECT_EQ(litert::nvidia::InPlaceStateInput(built->output_names[5]), 3)
        << built->output_names[5];

    litert::nvidia::TensorRtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    ASSERT_NE(runtime, nullptr);
    std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(
        built->engine.data(), built->engine.size()));
    ASSERT_NE(engine, nullptr);
    std::unique_ptr<nvinfer1::IEngineInspector> inspector(
        engine->createEngineInspector());
    const std::string layers =
        inspector->getEngineInformation(nvinfer1::LayerInformationFormat::kJSON);
    EXPECT_NE(layers.find("cuda_qsa_indexer_"), std::string::npos);

    std::unique_ptr<nvinfer1::IExecutionContext> ctx(
        engine->createExecutionContext());
    ASSERT_NE(ctx, nullptr);

    // Run both mid-block (100) and boundary-crossing (102) start positions.
    for (const int start_pos : {100, 102}) {
      SCOPED_TRACE(start_pos);
      std::vector<float> q_vals =
          random.Values(static_cast<size_t>(kRows) * kIndexHeads * kIndexDim);
      std::vector<float> k_vals =
          random.Values(static_cast<size_t>(kRows) * kIndexDim);
      std::vector<float> ring_init(4 * kIndexDim);
      for (size_t i = 0; i < ring_init.size(); ++i) {
        // Non-zero low FP32 mantissa bits that BF16 narrowing would destroy.
        ring_init[i] = 1.0f + 1.0f / 4096.0f +
                       static_cast<float>(i % 31) * 1.1920929e-5f;
      }
      std::vector<float> pool_init = random.Values(kBlocks * kIndexDim);
      if (fp16_ring) {
        q_vals = AsHalf(q_vals);
        k_vals = AsHalf(k_vals);
        ring_init = AsHalf(ring_init);
        pool_init = AsHalf(pool_init);
      }

      std::vector<uint8_t> mask_vals(static_cast<size_t>(kRows) * kCacheLen, 0);
      for (int t = 0; t < kRows; ++t) {
        for (int c = 0; c <= start_pos + t && c < kCacheLen; ++c) {
          mask_vals[static_cast<size_t>(t) * kCacheLen + c] = 1;
        }
      }

      auto pack_floats = [&](const std::vector<float>& vals) {
        std::vector<uint8_t> bytes(vals.size() * elem_bytes);
        if (fp16_ring) {
          const auto halfs = HalfBits(vals);
          std::memcpy(bytes.data(), halfs.data(), bytes.size());
        } else {
          std::memcpy(bytes.data(), vals.data(), bytes.size());
        }
        return bytes;
      };

      const std::vector<uint8_t> q_bytes = pack_floats(q_vals);
      const std::vector<uint8_t> k_bytes = pack_floats(k_vals);
      const std::vector<uint8_t> ring_bytes = pack_floats(ring_init);
      const std::vector<uint8_t> pool_bytes = pack_floats(pool_init);
      const int32_t pos_val = start_pos;

      const std::array<const void*, 6> in_data = {
          q_bytes.data(),    k_bytes.data(), ring_bytes.data(),
          pool_bytes.data(), &pos_val,       mask_vals.data()};
      const std::array<size_t, 6> in_sizes = {
          q_bytes.size(),    k_bytes.size(), ring_bytes.size(),
          pool_bytes.size(), sizeof(pos_val), mask_vals.size()};
      const std::array<size_t, 6> out_sizes = {
          ring_bytes.size(), ring_bytes.size(), ring_bytes.size(),
          static_cast<size_t>(kRows) * kTopk * sizeof(int32_t),
          ring_bytes.size(), pool_bytes.size()};

      std::array<void*, 6> d_in = {};
      std::array<void*, 6> d_out = {};
      for (size_t i = 0; i < 6; ++i) {
        ASSERT_EQ(cudaMalloc(&d_in[i], in_sizes[i]), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_in[i], in_data[i], in_sizes[i],
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_TRUE(ctx->setTensorAddress(built->input_names[i].c_str(),
                                          d_in[i]));
      }
      for (size_t i = 0; i < 6; ++i) {
        if (i == 5) {
          // Bind pool_out in place with pool input (as LiteRT-LM does).
          d_out[i] = d_in[3];
        } else {
          ASSERT_EQ(cudaMalloc(&d_out[i], out_sizes[i]), cudaSuccess);
        }
        ASSERT_TRUE(ctx->setTensorAddress(built->output_names[i].c_str(),
                                          d_out[i]));
      }

      cudaStream_t stream = nullptr;
      ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
      ASSERT_TRUE(ctx->enqueueV3(stream));
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

      std::array<std::vector<uint8_t>, 6> out_host;
      for (size_t i = 0; i < 6; ++i) {
        out_host[i].resize(out_sizes[i]);
        ASSERT_EQ(cudaMemcpy(out_host[i].data(), d_out[i], out_sizes[i],
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
      }

      cudaStreamDestroy(stream);
      for (size_t i = 0; i < 6; ++i) {
        if (i != 5) cudaFree(d_out[i]);
        cudaFree(d_in[i]);
      }

      // Compute expected multi-row and single-row reference outputs.
      const std::vector<float> k_in_engine =
          fp16_ring ? k_vals : AsBf16(k_vals);
      const std::vector<float> q_in_engine =
          fp16_ring ? q_vals : AsBf16(q_vals);
      ref::IndexerShape shape;
      shape.rows = kRows;
      shape.index_heads = kIndexHeads;
      shape.index_dim = kIndexDim;
      shape.rotary_dim = kRotary;
      shape.max_blocks = kBlocks;
      shape.block_topk = kTopk;
      shape.mask_len = kCacheLen;
      shape.scale = kIndexScale;
      shape.fp16_state = fp16_ring;

      std::vector<float> ref_ring = ring_init;
      std::vector<float> ref_pool = pool_init;
      const ref::Mask ref_mask{mask_vals.data(), nullptr, kCacheLen};
      const auto ref_res =
          ref::IndexerUpdate(shape, q_in_engine, k_in_engine, ref_ring,
                             ref_pool, norm, cos, sin, start_pos, ref_mask);

      EXPECT_EQ(FromBytes<int32_t>(out_host[3]), ref_res.topk);

      auto unpack = [&](const std::vector<uint8_t>& bytes) {
        return fp16_ring ? FromHalfBytes(bytes) : FromBytes<float>(bytes);
      };
      const std::vector<float> got_ring = unpack(out_host[4]);
      ASSERT_EQ(got_ring.size(), ref_ring.size());
      for (size_t i = 0; i < ref_ring.size(); ++i) {
        EXPECT_EQ(got_ring[i], ref_ring[i]) << "ring_out[" << i << "]";
      }

      // Check each per-row ring step output against both the exact step-update
      // formula (all 4 slots, bit-exact) and sequential single-row
      // IndexerUpdate (all live slots < (start_pos + t + 1) % 4).
      std::vector<float> expected_step = ring_init;
      std::vector<float> seq_ring = ring_init;
      std::vector<float> seq_pool = pool_init;
      ref::IndexerShape one_shape = shape;
      one_shape.rows = 1;
      for (int t = 0; t + 1 < kRows; ++t) {
        const int slot = (start_pos + t) % 4;
        for (int d = 0; d < kIndexDim; ++d) {
          expected_step[static_cast<size_t>(slot) * kIndexDim + d] =
              k_in_engine[static_cast<size_t>(t) * kIndexDim + d];
        }
        const std::vector<uint8_t> want_bytes = pack_floats(expected_step);
        EXPECT_EQ(out_host[t], want_bytes) << "vstep" << t << " exact bytes";

        const std::vector<float> q_row(
            q_in_engine.begin() +
                static_cast<size_t>(t) * kIndexHeads * kIndexDim,
            q_in_engine.begin() +
                static_cast<size_t>(t + 1) * kIndexHeads * kIndexDim);
        const std::vector<float> k_row(
            k_in_engine.begin() + static_cast<size_t>(t) * kIndexDim,
            k_in_engine.begin() + static_cast<size_t>(t + 1) * kIndexDim);
        const ref::Mask one_mask{
            mask_vals.data() + static_cast<size_t>(t) * kCacheLen, nullptr,
            kCacheLen};
        ref::IndexerUpdate(one_shape, q_row, k_row, seq_ring, seq_pool, norm,
                           cos, sin, start_pos + t, one_mask);
        const int live = (start_pos + t + 1) % 4;
        const std::vector<float> got_step = unpack(out_host[t]);
        for (int r = 0; r < live; ++r) {
          for (int d = 0; d < kIndexDim; ++d) {
            const size_t idx = static_cast<size_t>(r) * kIndexDim + d;
            EXPECT_EQ(got_step[idx], seq_ring[idx])
                << "vstep" << t << " live slot " << r << " dim " << d;
          }
        }
      }
    }
  }
}

}  // namespace
