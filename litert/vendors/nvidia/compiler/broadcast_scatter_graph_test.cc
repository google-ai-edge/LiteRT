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

// BROADCAST_TO and single-element shlo.scatter (element_scatter.h), lowered
// by the graph builder and gated by the partition policy:
//  - a chain of scatters over a constant INT32 base (including fan-out of 2)
//    matches the host reference;
//  - a FLOAT32 BROADCAST_TO with an INT64 target shape between ADD and MUL,
//    and a rank-expanding broadcast with an INT32 target shape, match the
//    host reference;
//  - partitioning selects both ops in a graph with cache-extension attention
//    unless LITERT_NVIDIA_TENSORRT_CACHE_EXTENSION_GRAPH_OPS=0, and leaves
//    both on the CPU in a graph without cache-extension attention.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/c/litert_compiler_plugin.h"
#include "litert/vendors/c/litert_compiler_plugin_api.h"
#include "litert/vendors/nvidia/compiler/element_scatter.h"
#include "litert/vendors/nvidia/compiler/region_source.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "litert/vendors/nvidia/tensorrt_logger.h"
#include "NvInfer.h"
#include "tflite/schema/schema_generated.h"

namespace {

constexpr auto kF32 = kLiteRtElementTypeFloat32;
constexpr auto kI32 = kLiteRtElementTypeInt32;
constexpr auto kI64 = kLiteRtElementTypeInt64;
constexpr auto kBool = kLiteRtElementTypeBool;
constexpr char kGraphOpsSwitch[] =
    "LITERT_NVIDIA_TENSORRT_CACHE_EXTENSION_GRAPH_OPS";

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

template <typename T>
std::vector<uint8_t> Bytes(const std::vector<T>& values) {
  std::vector<uint8_t> bytes(values.size() * sizeof(T));
  if (!values.empty()) {
    std::memcpy(bytes.data(), values.data(), bytes.size());
  }
  return bytes;
}

litert::compiler::Op View(LiteRtOpT& op) {
  return litert::compiler::Op(LrtGetCompilerContext(), &op);
}

litert::compiler::Subgraph View(LiteRtSubgraphT& subgraph) {
  return litert::compiler::Subgraph(LrtGetCompilerContext(), &subgraph);
}

// A test model with one entry subgraph, helper subgraphs, and owned constant
// storage.
class TestModel {
 public:
  TestModel() : entry_(model_.EmplaceSubgraph()) {}

  LiteRtTensorT& Tensor(const char* name, LiteRtElementType type,
                        std::vector<int32_t> dims) {
    auto& tensor = entry_.EmplaceTensor();
    tensor.SetName(name);
    tensor.SetType(MakeRankedTensorType(type, std::move(dims)));
    return tensor;
  }

  LiteRtTensorT& Input(const char* name, LiteRtElementType type,
                       std::vector<int32_t> dims) {
    auto& tensor = Tensor(name, type, std::move(dims));
    entry_.Inputs().push_back(&tensor);
    return tensor;
  }

  void Output(LiteRtTensorT& tensor) { entry_.Outputs().push_back(&tensor); }

  template <typename T>
  LiteRtTensorT& Constant(const char* name, LiteRtElementType type,
                          std::vector<int32_t> dims,
                          const std::vector<T>& values) {
    storage_.emplace_back(values.size() * sizeof(T));
    if (!values.empty()) {
      std::memcpy(storage_.back().data(), values.data(),
                  storage_.back().size());
    }
    auto& tensor = Tensor(name, type, std::move(dims));
    SetWeightsFromUnownedBuffer(
        tensor.Weights(), litert::BufferRef<uint8_t>(storage_.back().data(),
                                                     storage_.back().size()));
    return tensor;
  }

  LiteRtOpT& Op(LiteRtOpCode code, std::vector<LiteRtTensorT*> inputs,
                std::vector<LiteRtTensorT*> outputs) {
    auto& op = entry_.EmplaceOp();
    op.SetOpCode(code);
    for (auto* input : inputs) {
      litert::internal::AttachInput(input, op);
    }
    for (auto* output : outputs) {
      litert::internal::AttachOutput(output, op);
    }
    return op;
  }

  int32_t AddAssignBody() {
    const int32_t index = static_cast<int32_t>(model_.NumSubgraphs());
    auto& body = model_.EmplaceSubgraph();
    auto& old_val = body.EmplaceTensor();
    old_val.SetName("old");
    old_val.SetType(MakeRankedTensorType(kI32, {}));
    auto& new_val = body.EmplaceTensor();
    new_val.SetName("new");
    new_val.SetType(MakeRankedTensorType(kI32, {}));
    body.Inputs().push_back(&old_val);
    body.Inputs().push_back(&new_val);
    body.Outputs().push_back(&new_val);
    return index;
  }

  LiteRtOpT& Scatter(LiteRtTensorT& operand, LiteRtTensorT& indices,
                     LiteRtTensorT& update, LiteRtTensorT& out,
                     int32_t body_index) {
    auto& op =
        Op(kLiteRtOpCodeShloScatter, {&operand, &indices, &update}, {&out});
    tflite::StablehloScatterOptionsT options;
    options.update_computation_subgraph_index = body_index;
    tflite::BuiltinOptions2Union holder;
    holder.Set(std::move(options));
    litert::internal::SetTflOptions2(op, std::move(holder));
    return op;
  }

  template <typename OptionsT>
  LiteRtOpT& Binary(LiteRtOpCode code, LiteRtTensorT& a, LiteRtTensorT& b,
                    LiteRtTensorT& out) {
    auto& op = Op(code, {&a, &b}, {&out});
    OptionsT options;
    options.fused_activation_function = tflite::ActivationFunctionType_NONE;
    tflite::BuiltinOptionsUnion holder;
    holder.Set(std::move(options));
    litert::internal::SetTflOptions(op, std::move(holder));
    return op;
  }

  LiteRtOpT& Concat(LiteRtTensorT& a, LiteRtTensorT& b, LiteRtTensorT& out,
                    int axis) {
    auto& op = Op(kLiteRtOpCodeTflConcatenation, {&a, &b}, {&out});
    tflite::ConcatenationOptionsT options;
    options.axis = axis;
    options.fused_activation_function = tflite::ActivationFunctionType_NONE;
    tflite::BuiltinOptionsUnion holder;
    holder.Set(std::move(options));
    litert::internal::SetTflOptions(op, std::move(holder));
    return op;
  }

  LiteRtModelT& model() { return model_; }
  LiteRtSubgraphT& entry() { return entry_; }

 private:
  LiteRtModelT model_;
  LiteRtSubgraphT& entry_;
  std::deque<std::vector<uint8_t>> storage_;
};

// Compiles and runs a single entry subgraph on GPU.
class Session {
 public:
  void Build(TestModel* model) {
    const litert::nvidia::ScopedRegionSource regions(&model->model());
    const litert::compiler::Subgraph subgraph = View(model->entry());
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
    context_.reset(engine_->createExecutionContext());
    ASSERT_NE(context_, nullptr);
    for (const auto& name : input_names_) {
      input_bytes_.push_back(0);
      inputs_.push_back(nullptr);
      if (engine_->getTensorIOMode(name.c_str()) ==
          nvinfer1::TensorIOMode::kNONE) {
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

  void SetInput(int index, const std::vector<uint8_t>& bytes) {
    if (inputs_[index] == nullptr) return;
    ASSERT_EQ(bytes.size(), input_bytes_[index]) << input_names_[index];
    ASSERT_EQ(cudaMemcpy(inputs_[index], bytes.data(), bytes.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }

  void Run() {
    ASSERT_TRUE(context_->enqueueV3(stream_));
    ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
  }

  template <typename T>
  std::vector<T> OutputAs(int index) {
    std::vector<T> host(output_bytes_[index] / sizeof(T));
    EXPECT_EQ(cudaMemcpy(host.data(), outputs_[index], host.size() * sizeof(T),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return host;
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
  std::vector<void*> inputs_, outputs_;
  std::vector<size_t> input_bytes_, output_bytes_;
  cudaStream_t stream_ = nullptr;
};

class BroadcastScatterGraphTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
      GTEST_SKIP() << "no CUDA device";
    }
    SetEnvironment(kGraphOpsSwitch, nullptr);
  }
  void TearDown() override { SetEnvironment(kGraphOpsSwitch, nullptr); }
};

TEST_F(BroadcastScatterGraphTest, ScatterChainOverConstantBaseMatchesHost) {
  TestModel model;
  const int32_t body_idx = model.AddAssignBody();
  auto& runtime_upd = model.Input("runtime_upd", kI32, {});
  auto& base = model.Constant<int32_t>("base", kI32, {1, 1, 1, 7},
                                       {10, 20, 30, 40, 50, 60, 70});
  auto& idx0 = model.Constant<int32_t>("idx0", kI32, {4}, {0, 0, 0, 0});
  auto& upd0 = model.Constant<int32_t>("upd0", kI32, {}, {101});
  auto& s0 = model.Tensor("s0", kI32, {1, 1, 1, 7});
  model.Scatter(base, idx0, upd0, s0, body_idx);

  // s0 feeds two downstream scatters (fanout 2).
  auto& idx1 = model.Constant<int32_t>("idx1", kI32, {4}, {0, 0, 0, 2});
  auto& upd1 = model.Constant<int32_t>("upd1", kI32, {1}, {202});
  auto& s1 = model.Tensor("s1", kI32, {1, 1, 1, 7});
  model.Scatter(s0, idx1, upd1, s1, body_idx);

  auto& idx2 = model.Constant<int32_t>("idx2", kI32, {1, 4}, {0, 0, 0, 5});
  auto& s2 = model.Tensor("s2", kI32, {1, 1, 1, 7});
  model.Scatter(s0, idx2, runtime_upd, s2, body_idx);

  auto& idx3 = model.Constant<int32_t>("idx3", kI32, {4}, {0, 0, 0, 6});
  auto& upd3 = model.Constant<int32_t>("upd3", kI32, {1, 1, 1, 1}, {303});
  auto& s3 = model.Tensor("s3", kI32, {1, 1, 1, 7});
  model.Scatter(s1, idx3, upd3, s3, body_idx);

  model.Output(s3);
  model.Output(s2);

  Session session;
  ASSERT_NO_FATAL_FAILURE(session.Build(&model));
  session.SetInput(0, Bytes(std::vector<int32_t>{555}));
  ASSERT_NO_FATAL_FAILURE(session.Run());

  EXPECT_EQ(session.OutputAs<int32_t>(0),
            (std::vector<int32_t>{101, 20, 202, 40, 50, 60, 303}));
  EXPECT_EQ(session.OutputAs<int32_t>(1),
            (std::vector<int32_t>{101, 20, 30, 40, 50, 555, 70}));
}

TEST_F(BroadcastScatterGraphTest, Float32BroadcastBetweenAddAndMulMatchesHost) {
  constexpr int kRows = 4;
  constexpr int kCols = 16;
  TestModel model;
  auto& a = model.Input("a", kF32, {1, 1, kCols});
  auto& b = model.Input("b", kF32, {1, 1, kCols});
  auto& scale = model.Input("scale", kF32, {1, kRows, kCols});
  auto& target =
      model.Constant<int64_t>("target", kI64, {3}, {1, kRows, kCols});
  auto& sum = model.Tensor("sum", kF32, {1, 1, kCols});
  auto& bcast = model.Tensor("bcast", kF32, {1, kRows, kCols});
  auto& out = model.Tensor("out", kF32, {1, kRows, kCols});

  model.Binary<tflite::AddOptionsT>(kLiteRtOpCodeTflAdd, a, b, sum);
  model.Op(kLiteRtOpCodeTflBroadcastTo, {&sum, &target}, {&bcast});
  model.Binary<tflite::MulOptionsT>(kLiteRtOpCodeTflMul, bcast, scale, out);
  model.Output(out);

  Session session;
  ASSERT_NO_FATAL_FAILURE(session.Build(&model));

  // Values representable cleanly in BF16 and FP32.
  std::vector<float> a_vals(kCols), b_vals(kCols);
  for (int c = 0; c < kCols; ++c) {
    a_vals[c] = static_cast<float>(c - 8) * 0.25f;
    b_vals[c] = static_cast<float>((c * 3) % 7 - 3) * 0.5f;
  }
  std::vector<float> scale_vals(kRows * kCols);
  for (int r = 0; r < kRows; ++r) {
    for (int c = 0; c < kCols; ++c) {
      scale_vals[r * kCols + c] = static_cast<float>(r + 1) * 0.5f;
    }
  }
  session.SetInput(0, Bytes(a_vals));
  session.SetInput(1, Bytes(b_vals));
  session.SetInput(2, Bytes(scale_vals));
  ASSERT_NO_FATAL_FAILURE(session.Run());

  const std::vector<float> got = session.OutputAs<float>(0);
  ASSERT_EQ(got.size(), static_cast<size_t>(kRows * kCols));
  for (int r = 0; r < kRows; ++r) {
    for (int c = 0; c < kCols; ++c) {
      const float want = (a_vals[c] + b_vals[c]) * scale_vals[r * kCols + c];
      EXPECT_NEAR(got[r * kCols + c], want, 1e-2f) << "r=" << r << " c=" << c;
    }
  }
}

TEST_F(BroadcastScatterGraphTest, RankExpandingBroadcastWithInt32Target) {
  constexpr int kCols = 8;
  TestModel model;
  auto& x = model.Input("x", kF32, {kCols});
  auto& target = model.Constant<int32_t>("target", kI32, {3}, {2, 3, kCols});
  auto& out = model.Tensor("out", kF32, {2, 3, kCols});
  model.Op(kLiteRtOpCodeTflBroadcastTo, {&x, &target}, {&out});
  model.Output(out);

  Session session;
  ASSERT_NO_FATAL_FAILURE(session.Build(&model));
  std::vector<float> x_vals(kCols);
  for (int c = 0; c < kCols; ++c) {
    x_vals[c] = static_cast<float>(c - 4) * 0.5f;
  }
  session.SetInput(0, Bytes(x_vals));
  ASSERT_NO_FATAL_FAILURE(session.Run());
  const std::vector<float> got = session.OutputAs<float>(0);
  ASSERT_EQ(got.size(), static_cast<size_t>(2 * 3 * kCols));
  for (int i = 0; i < 2 * 3; ++i) {
    for (int c = 0; c < kCols; ++c) {
      EXPECT_NEAR(got[i * kCols + c], x_vals[c], 1e-2f);
    }
  }
}

// Helper to partition entry subgraph 0 of `model` via partition_v2 and return
// the selected op set.
absl::flat_hash_set<LiteRtOp> PartitionEntryV2(LiteRtModelT& model) {
  LiteRtInterface raw_interface = nullptr;
  EXPECT_EQ(LiteRtCompilerPluginQueryInterface(
                kLiteRtCompilerPluginInterfaceBasic,
                {LITERT_COMPILER_PLUGIN_ABI_VERSION_MAJOR,
                 LITERT_COMPILER_PLUGIN_ABI_VERSION_MINOR,
                 LITERT_COMPILER_PLUGIN_ABI_VERSION_PATCH},
                &raw_interface),
            kLiteRtStatusOk);
  const auto* api =
      static_cast<const LiteRtCompilerPluginInterface_V1*>(raw_interface);
  EXPECT_NE(api, nullptr);
  LiteRtCompilerPlugin plugin = nullptr;
  EXPECT_EQ(api->create_compiler_plugin(LrtGetCompilerContext(), &plugin,
                                        nullptr, nullptr),
            kLiteRtStatusOk);
  LiteRtOpListT selected;
  EXPECT_EQ(
      api->compiler_plugin_partition_v2(plugin, /*soc_model=*/nullptr, &model,
                                        /*subgraph_index=*/0, &selected),
      kLiteRtStatusOk);
  api->destroy_compiler_plugin(plugin);
  absl::flat_hash_set<LiteRtOp> ops;
  for (const auto& entry : selected.Values()) {
    ops.insert(entry.first);
  }
  return ops;
}

struct PartitionProbe {
  LiteRtOpT* broadcast = nullptr;
  LiteRtOpT* scatter = nullptr;
};

// Builds a model containing a large ADD -> BROADCAST_TO -> MUL chain and a
// scatter, optionally preceded by cache-extension attention.
PartitionProbe BuildPartitionProbe(TestModel* model, bool with_cache_ext) {
  const int32_t body_idx = model->AddAssignBody();
  PartitionProbe probe;
  if (with_cache_ext) {
    constexpr int kH = 2;
    constexpr int kS = 32;
    constexpr int kN = 3;
    constexpr int kD = 128;
    auto& k_cache = model->Input("kv_cache_k_0", kF32, {1, kH, kS, kD});
    auto& v_cache = model->Input("kv_cache_v_0", kF32, {1, kH, kD, kS});
    auto& k_rows = model->Input("k_rows", kF32, {1, kH, kN, kD});
    auto& v_rows = model->Input("v_rows", kF32, {1, kH, kD, kN});
    auto& q = model->Input("q", kF32, {1, kH * 2, kN, kD});
    auto& mask = model->Input("mask", kBool, {1, 1, kN, kS + kN});
    auto& params = model->Input("params", kI32, {1, 1, 1, 7});
    auto& keys = model->Tensor("keys", kF32, {1, kH, kS + kN, kD});
    auto& values = model->Tensor("values", kF32, {1, kH, kD, kS + kN});
    auto& attn = model->Tensor("attn", kF32, {1, kH * 2, kN, kD});
    model->Concat(k_cache, k_rows, keys, 2);
    model->Concat(v_cache, v_rows, values, 3);
    auto& sdpa = model->Op(kLiteRtOpCodeShloComposite,
                           {&q, &keys, &values, &mask, &params}, {&attn});
    tflite::StableHLOCompositeOptionsT comp;
    comp.name = "odml.sdpa_transposed";
    flexbuffers::Builder fbb;
    fbb.Map([&]() {
      fbb.Int("k_ts_idx", 2);
      fbb.Int("v_ts_idx", 3);
      fbb.Float("scale", 1.0f);
    });
    fbb.Finish();
    comp.composite_attributes = fbb.GetBuffer();
    tflite::BuiltinOptions2Union holder;
    holder.Set(std::move(comp));
    litert::internal::SetTflOptions2(sdpa, std::move(holder));
    model->Output(attn);
  }

  // Enough validated ops + bytes to pass small-partition filtering cleanly.
  auto& x = model->Input("x", kF32, {1, 1, 128});
  auto& y = model->Input("y", kF32, {1, 1, 128});
  auto& z = model->Input("z", kF32, {1, 32, 128});
  auto& shape = model->Constant<int64_t>("shape", kI64, {3}, {1, 32, 128});
  auto& sum = model->Tensor("sum", kF32, {1, 1, 128});
  auto& bcast = model->Tensor("bcast", kF32, {1, 32, 128});
  auto& prod = model->Tensor("prod", kF32, {1, 32, 128});
  model->Binary<tflite::AddOptionsT>(kLiteRtOpCodeTflAdd, x, y, sum);
  probe.broadcast =
      &model->Op(kLiteRtOpCodeTflBroadcastTo, {&sum, &shape}, {&bcast});
  model->Binary<tflite::MulOptionsT>(kLiteRtOpCodeTflMul, bcast, z, prod);

  auto& base = model->Constant<int32_t>("base", kI32, {1, 1, 1, 7},
                                        {0, 0, 0, 0, 0, 0, 0});
  auto& idx = model->Constant<int32_t>("idx", kI32, {4}, {0, 0, 0, 2});
  auto& upd = model->Constant<int32_t>("upd", kI32, {}, {9});
  auto& scattered = model->Tensor("scattered", kI32, {1, 1, 1, 7});
  probe.scatter = &model->Scatter(base, idx, upd, scattered, body_idx);

  // Follow with enough EXPs on the 16 KiB tensor so any surrounding island
  // exceeds min_ops and min_output_bytes.
  LiteRtTensorT* cur = &prod;
  for (int i = 0; i < 8; ++i) {
    auto& next =
        model->Tensor(("exp_" + std::to_string(i)).c_str(), kF32, {1, 32, 128});
    auto& exp_op = model->Op(kLiteRtOpCodeTflExp, {cur}, {&next});
    tflite::BuiltinOptionsUnion opt;
    opt.Set(tflite::ExpOptionsT{});
    litert::internal::SetTflOptions(exp_op, std::move(opt));
    cur = &next;
  }
  model->Output(*cur);
  model->Output(scattered);
  return probe;
}

TEST_F(BroadcastScatterGraphTest,
       WithoutCacheExtensionBothOpsStayOnCpuAndWithItTheyJoin) {
  // Without cache-extension attention: neither op is selected.
  {
    TestModel plain;
    const PartitionProbe probe =
        BuildPartitionProbe(&plain, /*with_cache_ext=*/false);
    const auto selected = PartitionEntryV2(plain.model());
    EXPECT_EQ(selected.count(probe.broadcast), 0u);
    EXPECT_EQ(selected.count(probe.scatter), 0u);
  }
  // With cache-extension attention: both ops are selected.
  {
    TestModel extended;
    const PartitionProbe probe =
        BuildPartitionProbe(&extended, /*with_cache_ext=*/true);
    const auto selected = PartitionEntryV2(extended.model());
    EXPECT_EQ(selected.count(probe.broadcast), 1u);
    EXPECT_EQ(selected.count(probe.scatter), 1u);

    // Switch = 0 keeps both ops on CPU.
    SetEnvironment(kGraphOpsSwitch, "0");
    const auto off = PartitionEntryV2(extended.model());
    EXPECT_EQ(off.count(probe.broadcast), 0u);
    EXPECT_EQ(off.count(probe.scatter), 0u);
  }
}

TEST_F(BroadcastScatterGraphTest, TrackedOpsReportTokensAndSupport) {
  TestModel model;
  const int32_t body_idx = model.AddAssignBody();
  auto& base = model.Constant<int32_t>("base", kI32, {1, 1, 1, 7},
                                       {0, 0, 0, 0, 0, 0, 0});
  auto& idx = model.Constant<int32_t>("idx", kI32, {4}, {0, 0, 0, 0});
  auto& upd = model.Constant<int32_t>("upd", kI32, {}, {1});
  auto& out = model.Tensor("out", kI32, {1, 1, 1, 7});
  LiteRtOpT& scatter = model.Scatter(base, idx, upd, out, body_idx);

  // Without ScopedRegionSource: declined with no_region_source.
  EXPECT_FALSE(litert::nvidia::IsTensorRtOpSupported(View(scatter)));
  auto tracked = litert::nvidia::DescribeTrackedTensorRtOp(View(scatter));
  EXPECT_STREQ(tracked.kind, litert::nvidia::kElementScatterTrackedKind);
  EXPECT_STREQ(tracked.reject_reason,
               litert::nvidia::kElementScatterNoRegionSource);

  // With ScopedRegionSource: accepted.
  {
    const litert::nvidia::ScopedRegionSource regions(&model.model());
    EXPECT_TRUE(litert::nvidia::IsTensorRtOpSupported(View(scatter)));
    tracked = litert::nvidia::DescribeTrackedTensorRtOp(View(scatter));
    EXPECT_STREQ(tracked.kind, litert::nvidia::kElementScatterTrackedKind);
    EXPECT_EQ(tracked.reject_reason, nullptr);
  }
}

}  // namespace
