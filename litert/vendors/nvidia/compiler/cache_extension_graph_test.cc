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

// odml.sdpa_transposed over caches the graph only reads, each extended by
// rows of the graph's own (cache_extension.h), lowered by the graph builder:
//  - with the caches listed as another engine's and the value cache as held
//    in rows, the engine declares them as that engine stores them (FP16, the
//    values as [B, H, S, D]) and the attention holds to the host reference
//    over the cache followed by the rows, for one attention and for several
//    over the same caches;
//  - without the options the compilation fails and says which cache to list
//    in which option;
//  - with LITERT_NVIDIA_TENSORRT_CACHE_EXTENSION_ATTENTION=0 the composite
//    is not taken, and the compile log's token says why.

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
#include "litert/c/litert_op_code.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/cache_layout.h"
#include "litert/vendors/nvidia/compiler/cache_extension.h"
#include "litert/vendors/nvidia/compiler/quant_attention_test_graph.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "litert/vendors/nvidia/tensorrt_logger.h"
#include "NvInfer.h"
#include "litert/vendors/nvidia/trtllm/general_attention_reference.h"
#include "tflite/schema/schema_generated.h"

namespace {

namespace ref = litert::nvidia::general_reference;
using litert::nvidia::quant_test::Graph;

constexpr auto kF32 = kLiteRtElementTypeFloat32;
constexpr auto kI32 = kLiteRtElementTypeInt32;
constexpr auto kBool = kLiteRtElementTypeBool;

// A block the decode kernel takes: depth 128 and, per KV head, the rows of
// two query heads over three tokens. The cache's length is odd and neither it
// nor the extended length is a multiple of the kernels' tile of 16 keys.
constexpr int kHeads = 2;
constexpr int kGroup = 2;
constexpr int kQueryHeads = kHeads * kGroup;
constexpr int kDepth = 128;
constexpr int kSeq = 41;
constexpr int kNew = 3;
constexpr int kKeys = kSeq + kNew;
constexpr char kSwitch[] = "LITERT_NVIDIA_TENSORRT_CACHE_EXTENSION_ATTENTION";
constexpr char kKeyCache[] = "kv_cache_k_0";
constexpr char kValueCache[] = "kv_cache_v_0";

// The inputs of a graph: the two caches, then five per attention.
constexpr int kKeyCacheInput = 0;
constexpr int kValueCacheInput = 1;
constexpr int kInputsPerBlock = 5;
int QueryInput(int block) { return 2 + kInputsPerBlock * block; }
int KeyRowsInput(int block) { return QueryInput(block) + 1; }
int ValueRowsInput(int block) { return QueryInput(block) + 2; }
int MaskInput(int block) { return QueryInput(block) + 3; }
int ParamsInput(int block) { return QueryInput(block) + 4; }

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

std::vector<uint16_t> HalfBits(const std::vector<float>& values) {
  std::vector<uint16_t> bits(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    bits[i] = FloatToHalfBits(values[i]);
  }
  return bits;
}

template <typename T>
std::vector<uint8_t> Bytes(const std::vector<T>& values) {
  std::vector<uint8_t> bytes(values.size() * sizeof(T));
  std::memcpy(bytes.data(), values.data(), bytes.size());
  return bytes;
}

// Values that FLOAT32, BF16 and FP16 all hold exactly: seven-bit integers
// over a power of two. The engine computes in BF16 and reads the caches in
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

// [H, rows, D] as [H, D, rows].
std::vector<float> RowsAsColumns(const std::vector<float>& rows, int count) {
  std::vector<float> columns(rows.size());
  for (int h = 0; h < kHeads; ++h) {
    for (int j = 0; j < count; ++j) {
      for (int d = 0; d < kDepth; ++d) {
        columns[(static_cast<size_t>(h) * kDepth + d) * count + j] =
            rows[(static_cast<size_t>(h) * count + j) * kDepth + d];
      }
    }
  }
  return columns;
}

// The ops of one attention over the caches of a graph.
struct Block {
  LiteRtOpT* keys = nullptr;
  LiteRtOpT* values = nullptr;
  LiteRtOpT* attention = nullptr;
};

LiteRtOpT& Concat(Graph* graph, LiteRtTensorT& cache, LiteRtTensorT& rows,
                  LiteRtTensorT& result, int axis) {
  auto& op =
      graph->Op(kLiteRtOpCodeTflConcatenation, {&cache, &rows}, {&result});
  tflite::ConcatenationOptionsT options;
  options.axis = axis;
  tflite::BuiltinOptionsUnion holder;
  holder.Set(std::move(options));
  litert::internal::SetTflOptions(op, std::move(holder));
  return op;
}

// `blocks` attentions over one pair of FLOAT32 caches, each over the caches
// extended by its own rows. Inputs: the key cache [1, H, S, D], the value
// cache [1, H, D, S], then per attention the query [1, Hq, n, D], the key
// rows [1, H, n, D], the value rows [1, H, D, n], the mask [1, 1, n, S + n]
// and the params. Outputs: the attentions [1, Hq, n, D].
std::vector<Block> BuildExtendedAttention(Graph* graph, int blocks = 1) {
  auto& key_cache = graph->Input(kKeyCache, kF32, {1, kHeads, kSeq, kDepth});
  auto& value_cache =
      graph->Input(kValueCache, kF32, {1, kHeads, kDepth, kSeq});
  std::vector<Block> result;
  for (int b = 0; b < blocks; ++b) {
    const auto named = [b](const char* base) {
      return base + std::string("_") + std::to_string(b);
    };
    auto& query =
        graph->Input(named("q").c_str(), kF32, {1, kQueryHeads, kNew, kDepth});
    auto& key_rows =
        graph->Input(named("k").c_str(), kF32, {1, kHeads, kNew, kDepth});
    auto& value_rows =
        graph->Input(named("v").c_str(), kF32, {1, kHeads, kDepth, kNew});
    auto& mask =
        graph->Input(named("mask").c_str(), kBool, {1, 1, kNew, kKeys});
    auto& params =
        graph->Input(named("param_tensor").c_str(), kI32, {1, 1, 1, 7});
    auto& keys =
        graph->Tensor(named("keys").c_str(), kF32, {1, kHeads, kKeys, kDepth});
    auto& values = graph->Tensor(named("values").c_str(), kF32,
                                 {1, kHeads, kDepth, kKeys});
    auto& attention = graph->Tensor(named("attention").c_str(), kF32,
                                    {1, kQueryHeads, kNew, kDepth});
    Block block;
    block.keys = &Concat(graph, key_cache, key_rows, keys, 2);
    block.values = &Concat(graph, value_cache, value_rows, values, 3);
    block.attention = &graph->Composite(
        litert::nvidia::kSdpaTransposedCompositeName,
        [](flexbuffers::Builder* attributes) {
          attributes->Bool("from_cache_update", true);
          attributes->Bool("is_causal", false);
          attributes->Int("k_ts_idx", 2);
          attributes->Float("scale", 1.0f);
          attributes->Int("v_ts_idx", 3);
        },
        {&query, &keys, &values, &mask, &params}, {&attention});
    graph->Output(attention);
    result.push_back(block);
  }
  return result;
}

litert::compiler::Op View(LiteRtOpT& op) {
  return litert::compiler::Op(LrtGetCompilerContext(), &op);
}

litert::compiler::Subgraph View(Graph* graph) {
  return litert::compiler::Subgraph(LrtGetCompilerContext(), &graph->Get());
}

// The names the cache options list: the caches another engine keeps, and
// the value cache among them that it holds as rows.
std::vector<std::string> SharedCaches() { return {kKeyCache, kValueCache}; }
std::vector<std::string> ReadOnlyValueCaches() { return {kValueCache}; }

// The engine of a graph compiled with the cache options, with a device
// buffer per input and output the engine has (TensorRT may drop an input
// nothing reads, as the params of the masked composite).
class Session {
 public:
  void Build(Graph* graph) {
    const litert::compiler::Subgraph subgraph = View(graph);
    for (const auto& op : subgraph.Ops()) {
      ASSERT_TRUE(litert::nvidia::IsTensorRtOpSupported(op))
          << "op code " << op.Code();
    }
    const std::vector<std::string> read_only = ReadOnlyValueCaches();
    const std::vector<std::string> shared = SharedCaches();
    auto built = litert::nvidia::BuildTensorRtEngine(
        subgraph, read_only, /*weight_store=*/nullptr, shared);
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
      input_bytes_.push_back(0);
      inputs_.push_back(nullptr);
      if (!HasTensor(name)) {
        continue;
      }
      input_bytes_.back() = TensorBytes(name);
      ASSERT_EQ(cudaMalloc(&inputs_.back(), input_bytes_.back()), cudaSuccess);
      ASSERT_TRUE(context_->setTensorAddress(name.c_str(), inputs_.back()));
    }
    for (const auto& name : output_names_) {
      output_bytes_.push_back(TensorBytes(name));
      outputs_.push_back(nullptr);
      ASSERT_EQ(cudaMalloc(&outputs_.back(), output_bytes_.back()),
                cudaSuccess);
      ASSERT_TRUE(context_->setTensorAddress(name.c_str(), outputs_.back()));
    }
    ASSERT_EQ(cudaStreamCreate(&stream_), cudaSuccess);
  }

  ~Session() {
    if (stream_ != nullptr) cudaStreamDestroy(stream_);
    for (void* pointer : inputs_) cudaFree(pointer);
    for (void* pointer : outputs_) cudaFree(pointer);
  }

  // Sets input `index`; nothing for an input the engine does not have.
  void SetInput(int index, const std::vector<uint8_t>& bytes) {
    if (inputs_[index] == nullptr) {
      return;
    }
    ASSERT_EQ(bytes.size(), input_bytes_[index]) << input_names_[index];
    ASSERT_EQ(cudaMemcpy(inputs_[index], bytes.data(), bytes.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }
  void Run() {
    ASSERT_TRUE(context_->enqueueV3(stream_));
    ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
  }
  std::vector<float> Output(int index) {
    std::vector<float> host(output_bytes_[index] / sizeof(float));
    EXPECT_EQ(cudaMemcpy(host.data(), outputs_[index],
                         host.size() * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    return host;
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
  bool HasTensor(const std::string& name) const {
    return engine_->getTensorIOMode(name.c_str()) !=
           nvinfer1::TensorIOMode::kNONE;
  }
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
  std::vector<void*> inputs_, outputs_;
  std::vector<size_t> input_bytes_, output_bytes_;
  std::string layers_;
  cudaStream_t stream_ = nullptr;
};

// The caches of a run, as the engine that keeps them stores them: rows
// [H, S, D], the values too.
struct HostCaches {
  std::vector<float> keys;
  std::vector<float> values;
};

// Feeds `session` the caches and, for each of its `blocks` attentions, a
// query, rows and a mask, runs it and holds each attention to the host
// reference over the cache followed by the rows.
void RunAndCompare(Session* session, int blocks, uint32_t seed) {
  ExactValues random(seed);
  const size_t cache_count = static_cast<size_t>(kHeads) * kSeq * kDepth;
  const size_t rows_count = static_cast<size_t>(kHeads) * kNew * kDepth;
  const size_t query_count = static_cast<size_t>(kQueryHeads) * kNew * kDepth;
  HostCaches caches;
  caches.keys = random.Values(cache_count, 128.0f);
  caches.values = random.Values(cache_count, 32.0f);
  session->SetInput(kKeyCacheInput, Bytes(HalfBits(caches.keys)));
  session->SetInput(kValueCacheInput, Bytes(HalfBits(caches.values)));

  struct Fed {
    std::vector<float> query;
    std::vector<float> key_rows;
    std::vector<float> value_rows;
    std::vector<uint8_t> mask;
  };
  std::vector<Fed> fed(blocks);
  for (int b = 0; b < blocks; ++b) {
    Fed& block = fed[b];
    block.query = random.Values(query_count, 128.0f);
    block.key_rows = random.Values(rows_count, 128.0f);
    block.value_rows = random.Values(rows_count, 32.0f);
    // Token t sees about three in four of the cached keys and the graph's
    // rows up to its own.
    block.mask.assign(static_cast<size_t>(kNew) * kKeys, 0);
    for (int t = 0; t < kNew; ++t) {
      uint8_t* row = block.mask.data() + static_cast<size_t>(t) * kKeys;
      for (int j = 0; j < kSeq; ++j) {
        row[j] = (random.NextBits() >> 9) % 4 != 0 ? 1 : 0;
      }
      for (int j = 0; j <= t; ++j) {
        row[kSeq + j] = 1;
      }
    }
    session->SetInput(QueryInput(b), Bytes(block.query));
    session->SetInput(KeyRowsInput(b), Bytes(block.key_rows));
    session->SetInput(ValueRowsInput(b),
                      Bytes(RowsAsColumns(block.value_rows, kNew)));
    session->SetInput(MaskInput(b), block.mask);
    session->SetInput(ParamsInput(b), Bytes(std::vector<int32_t>(7, 0)));
  }
  ASSERT_NO_FATAL_FAILURE(session->Run());

  ref::Caches host;
  host.heads = kHeads;
  host.len = kSeq;
  host.depth = kDepth;
  host.bits = 0;
  host.k = caches.keys;
  host.v = RowsAsColumns(caches.values, kSeq);
  // The query heads of a KV head are its rows, head-major; row r takes the
  // mask row of its token, r % n.
  ref::AttentionCase attention;
  attention.kv_heads = kHeads;
  attention.rows = kGroup * kNew;
  attention.depth = kDepth;
  attention.new_len = kNew;
  attention.mask_rows = kNew;
  attention.bool_mask = true;
  for (int b = 0; b < blocks; ++b) {
    SCOPED_TRACE(::testing::Message() << "attention " << b);
    const Fed& block = fed[b];
    const std::vector<double> want = ref::Attention(
        attention, host, block.query, block.key_rows, block.value_rows,
        std::vector<float>(block.mask.begin(), block.mask.end()));
    const std::vector<float> got = session->Output(b);
    ASSERT_EQ(got.size(), want.size());
    // The engine's attention is BF16 inside: the tolerance of the kernels'
    // own tests for BF16.
    for (int row = 0; row < kQueryHeads * kNew; ++row) {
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
  }
}

class CacheExtensionGraphTest : public ::testing::Test {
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

TEST_F(CacheExtensionGraphTest, ReadsTheCachesAsTheirEngineStoresThem) {
  Graph graph;
  BuildExtendedAttention(&graph);
  Session session;
  ASSERT_NO_FATAL_FAILURE(session.Build(&graph));
  EXPECT_TRUE(session.LayersMention("cuda_decode_attention"));

  // FP16 rows [1, H, S, D] for both caches, the value cache named as rows.
  const std::vector<int64_t> rows = {1, kHeads, kSeq, kDepth};
  for (const int input : {kKeyCacheInput, kValueCacheInput}) {
    SCOPED_TRACE(input == kKeyCacheInput ? "key cache" : "value cache");
    const std::string& name = session.input_name(input);
    const auto dims = session.engine().getTensorShape(name.c_str());
    EXPECT_EQ(session.engine().getTensorDataType(name.c_str()),
              nvinfer1::DataType::kHALF);
    EXPECT_EQ(std::vector<int64_t>(dims.d, dims.d + dims.nbDims), rows);
    EXPECT_EQ(litert::nvidia::IsTransposedValueCacheTensor(name),
              input == kValueCacheInput);
  }
}

TEST_F(CacheExtensionGraphTest, AttendsOverTheCacheFollowedByTheRows) {
  Graph graph;
  BuildExtendedAttention(&graph);
  Session session;
  ASSERT_NO_FATAL_FAILURE(session.Build(&graph));
  for (const uint32_t seed : {43u, 47u}) {
    SCOPED_TRACE(::testing::Message() << "seed " << seed);
    ASSERT_NO_FATAL_FAILURE(RunAndCompare(&session, /*blocks=*/1, seed));
  }
}

TEST_F(CacheExtensionGraphTest, SeveralAttentionsExtendTheSameCaches) {
  Graph graph;
  BuildExtendedAttention(&graph, /*blocks=*/3);
  Session session;
  ASSERT_NO_FATAL_FAILURE(session.Build(&graph));
  ASSERT_NO_FATAL_FAILURE(RunAndCompare(&session, /*blocks=*/3, 53));
}

TEST_F(CacheExtensionGraphTest, WithoutTheOptionsTheErrorNamesThem) {
  Graph graph;
  BuildExtendedAttention(&graph);
  const litert::compiler::Subgraph subgraph = View(&graph);
  const std::vector<std::string> read_only = ReadOnlyValueCaches();
  const std::vector<std::string> shared = SharedCaches();

  // No option: the key cache is the first that is not known.
  auto built = litert::nvidia::BuildTensorRtEngine(subgraph);
  ASSERT_FALSE(built.HasValue());
  std::string message = built.Error().Message();
  EXPECT_NE(message.find(kKeyCache), std::string::npos) << message;
  EXPECT_NE(message.find(LITERT_NVIDIA_SHARED_CACHE_INPUTS_ID),
            std::string::npos)
      << message;
  EXPECT_NE(message.find(LITERT_NVIDIA_READ_ONLY_VALUE_CACHE_OPTIONS_ID),
            std::string::npos)
      << message;

  // Both caches another engine's, the value cache not declared as rows.
  built = litert::nvidia::BuildTensorRtEngine(subgraph, {},
                                              /*weight_store=*/nullptr, shared);
  ASSERT_FALSE(built.HasValue());
  message = built.Error().Message();
  EXPECT_NE(message.find(kValueCache), std::string::npos) << message;
  EXPECT_NE(message.find(LITERT_NVIDIA_READ_ONLY_VALUE_CACHE_OPTIONS_ID),
            std::string::npos)
      << message;

  // The value cache declared as rows, but not as another engine's.
  built = litert::nvidia::BuildTensorRtEngine(subgraph, read_only);
  ASSERT_FALSE(built.HasValue());
  message = built.Error().Message();
  EXPECT_NE(message.find(kValueCache), std::string::npos) << message;
  EXPECT_NE(message.find("shared cache input"), std::string::npos) << message;
}

TEST_F(CacheExtensionGraphTest, SwitchOffLeavesTheComposite) {
  Graph graph;
  const Block block = BuildExtendedAttention(&graph).front();
  EXPECT_TRUE(litert::nvidia::IsTensorRtOpSupported(View(*block.attention)));
  for (LiteRtOpT* op : {block.keys, block.values}) {
    const auto tracked = litert::nvidia::DescribeTrackedTensorRtOp(View(*op));
    EXPECT_STREQ(tracked.kind, litert::nvidia::kCacheExtensionTrackedKind);
    EXPECT_EQ(tracked.reject_reason, nullptr);
  }
  EXPECT_EQ(
      litert::nvidia::DescribeTrackedTensorRtOp(View(*block.attention)).kind,
      nullptr);

  SetEnvironment(kSwitch, "0");
  EXPECT_FALSE(litert::nvidia::IsTensorRtOpSupported(View(*block.attention)));
  for (LiteRtOpT* op : {block.keys, block.values}) {
    // Still a CONCATENATION the engine can hold.
    EXPECT_TRUE(litert::nvidia::IsTensorRtOpSupported(View(*op)));
    const auto tracked = litert::nvidia::DescribeTrackedTensorRtOp(View(*op));
    EXPECT_STREQ(tracked.kind, litert::nvidia::kCacheExtensionTrackedKind);
    EXPECT_STREQ(tracked.reject_reason,
                 litert::nvidia::kCacheExtensionSwitchOff);
  }
  // A value cache declared as rows is then read by an op that does not
  // take rows: the options are refused, as before the form.
  const std::vector<std::string> read_only = ReadOnlyValueCaches();
  const std::vector<std::string> shared = SharedCaches();
  const auto built = litert::nvidia::BuildTensorRtEngine(
      View(&graph), read_only, /*weight_store=*/nullptr, shared);
  EXPECT_FALSE(built.HasValue());
}

TEST_F(CacheExtensionGraphTest, ACacheComputedInTheGraphIsNotTaken) {
  // The keys extend a tensor of the graph, not an input: no extension, and
  // the composite is left to its decomposition.
  Graph graph;
  auto& source = graph.Input("source", kF32, {1, kHeads, kSeq, kDepth});
  auto& key_cache =
      graph.Reshape(source, "computed", kF32, {1, kHeads, kSeq, kDepth}, 0.0f);
  auto& value_cache = graph.Input(kValueCache, kF32, {1, kHeads, kDepth, kSeq});
  auto& query = graph.Input("q", kF32, {1, kQueryHeads, kNew, kDepth});
  auto& key_rows = graph.Input("k", kF32, {1, kHeads, kNew, kDepth});
  auto& value_rows = graph.Input("v", kF32, {1, kHeads, kDepth, kNew});
  auto& mask = graph.Input("mask", kBool, {1, 1, kNew, kKeys});
  auto& params = graph.Input("param_tensor", kI32, {1, 1, 1, 7});
  auto& keys = graph.Tensor("keys", kF32, {1, kHeads, kKeys, kDepth});
  auto& values = graph.Tensor("values", kF32, {1, kHeads, kDepth, kKeys});
  auto& attention =
      graph.Tensor("attention", kF32, {1, kQueryHeads, kNew, kDepth});
  LiteRtOpT& concat = Concat(&graph, key_cache, key_rows, keys, 2);
  Concat(&graph, value_cache, value_rows, values, 3);
  LiteRtOpT& composite =
      graph.Composite(litert::nvidia::kSdpaTransposedCompositeName,
                      [](flexbuffers::Builder* attributes) {
                        attributes->Int("k_ts_idx", 2);
                        attributes->Float("scale", 1.0f);
                        attributes->Int("v_ts_idx", 3);
                      },
                      {&query, &keys, &values, &mask, &params}, {&attention});
  graph.Output(attention);
  EXPECT_FALSE(litert::nvidia::IsTensorRtOpSupported(View(composite)));
  const auto tracked = litert::nvidia::DescribeTrackedTensorRtOp(View(concat));
  EXPECT_STREQ(tracked.kind, litert::nvidia::kCacheExtensionTrackedKind);
  EXPECT_STREQ(tracked.reject_reason,
               litert::nvidia::kCacheExtensionBaseNotGraphInput);
}

}  // namespace
