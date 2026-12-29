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
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/compiler/cc/litert_op_options.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/compiler/mamba2_lowering.h"
#include "litert/vendors/nvidia/compiler/mamba2_match.h"
#include "litert/vendors/nvidia/compiler/mamba2_testdata.h"
#include "NvInfer.h"
#include "litert/vendors/nvidia/trtllm/mamba2_block_params.h"
#include "tflite/schema/schema_generated.h"

#ifndef NEMOTRON_GRAPH_HOST_ONLY
#include "absl/flags/flag.h"  // from @com_google_absl
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/compiler/mamba2_plugin.h"
#include "litert/vendors/nvidia/trtllm/mamba2_reference.h"
#include "litert/vendors/nvidia/trtllm/slot_test_util.h"

ABSL_FLAG(std::string, external_tflite_path, "",
          "Also run a static FP32 mixer chain (.tflite) with a BOOL mask "
          "or no mask");
#endif

namespace litert::nvidia {
namespace {

using compiler::Op;
using compiler::Subgraph;
using compiler::Tensor;
using mamba2_testdata::GoldenRun;
using nvinfer1::DataType;
using nvinfer1::Dims;
using nvinfer1::ITensor;

// Exercise the default fusion policy and FP32 activations independently of
// any process-wide overrides on the machine running the standalone binary.
bool EnvEnabled(const char*, bool default_value) { return default_value; }
bool Fp16ActivationsEnabled() { return false; }

Expected<Dims> NetworkShape(const Tensor& t) {
  LITERT_ASSIGN_OR_RETURN(auto type, t.RankedTensorType());
  Dims dims{};
  for (const auto d : type.Layout().Dimensions()) {
    if (d <= 0 || dims.nbDims == Dims::MAX_DIMS) {
      return Unexpected(kLiteRtStatusErrorUnsupported,
                        "Expected a static shape");
    }
    dims.d[dims.nbDims++] = d;
  }
  return dims;
}

// Projection operands have matching ranks after leading singleton padding.
// A negative reduction axis means the native matrix multiply layer.
struct ProjectionPlan {
  Dims x;
  Dims w;
  bool adj_x;
  bool adj_y;
  int reduction_axis = -1;
};

ProjectionPlan PlanProjection(Dims x, Dims w, bool adj_x, bool adj_y) {
  const ProjectionPlan native{x, w, adj_x, adj_y};
  // TRT-RTX AOT can still use TF32 for MatrixMultiply after clearFlag(kTF32).
  // For the small FP32 projections around the plugin, contract the shared
  // axis explicitly: [..., T, 1, K] * [..., 1, N, K] -> sum over K.
  // Keep matrix multiplication for transposed LHS or large external graphs
  // so the test never materializes more than 64 MiB of intermediate products.
  const int rank = x.nbDims;
  if (adj_x || rank < 2 || rank >= Dims::MAX_DIMS || w.nbDims != rank ||
      x.d[rank - 1] != w.d[adj_y ? rank - 1 : rank - 2]) return native;
  const int axis = adj_y ? rank : rank - 1;
  x.d[rank] = adj_y ? x.d[rank - 1] : 1;
  if (adj_y) x.d[rank - 1] = 1;
  w.d[rank] = w.d[rank - 1];
  w.d[rank - 1] = w.d[rank - 2];
  w.d[rank - 2] = 1;
  ++x.nbDims;
  ++w.nbDims;
  int64_t capacity = (64 << 20) / sizeof(float);
  for (int i = 0; i <= rank; ++i) {
    const int64_t extent = std::max(x.d[i], w.d[i]);
    if (extent <= 0 || extent > capacity) return native;
    capacity /= extent;
  }
  return {x, w, adj_x, adj_y, axis};
}

// The same enclosing-class contract as the graph builder. The host target
// compiles both includes and runs the finder but never builds a TRT network.
class GraphHarness {
 public:
  Expected<void> Find(const Subgraph& graph) {
    for (const Op& op : graph.Ops()) {
      op_order_.emplace(op.Get(), op_order_.size());
    }
    return FindNemotronBlocks(graph);
  }

  bool Absorbed(LiteRtOp op) const {
    return mamba2_anchor_ops_.count(op) || unlowered_ops_.count(op);
  }

  size_t BlockCount() const { return mamba2_blocks_.size(); }
  size_t AnchorCount() const { return mamba2_anchor_ops_.size(); }

#ifndef NEMOTRON_GRAPH_HOST_ONLY
  // At large shapes supply the post-matching boundary directly, without
  // embedding large projection weights. The exported cases always use Find.
  void AddRegion(Mamba2BlockMatch match) {
    mamba2_anchor_ops_.emplace(match.anchor, mamba2_blocks_.size());
    unlowered_ops_.insert(match.members.begin(), match.members.end());
    mamba2_blocks_.push_back(std::move(match));
  }

  Expected<void> Lower(nvinfer1::IBuilder& builder, const Subgraph& graph) {
    network_.reset(builder.createNetworkV2(0));
    if (!network_) {
      return Unexpected(kLiteRtStatusErrorCompilation, "No network");
    }
    const auto inputs = graph.Inputs();
    for (size_t i = 0; i < inputs.size(); ++i) {
      const Tensor& t = inputs[i];
      if (t.ElementType() != ElementType::Float32 &&
          t.ElementType() != ElementType::Bool) {
        return Unexpected(kLiteRtStatusErrorUnsupported,
                          "Expected FP32 or BOOL");
      }
      const auto type = t.ElementType() == ElementType::Bool ? DataType::kBOOL
                                                            : DataType::kFLOAT;
      LITERT_ASSIGN_OR_RETURN(auto dims, NetworkShape(t));
      auto* input = network_->addInput(KeepName(InputName(i)), type, dims);
      LITERT_RETURN_IF_ERROR(SetOutputTensor(t, input));
    }
    for (const Op& op : graph.Ops()) {
      const auto anchor = mamba2_anchor_ops_.find(op.Get());
      if (anchor != mamba2_anchor_ops_.end()) {
        LITERT_RETURN_IF_ERROR(LowerMamba2Block(op, anchor->second));
      } else if (!unlowered_ops_.count(op.Get())) {
        LITERT_RETURN_IF_ERROR(LowerOutside(op));
      }
    }
    const auto outputs = graph.Outputs();
    for (size_t i = 0; i < outputs.size(); ++i) {
      LITERT_ASSIGN_OR_RETURN(auto* out, GetTensor(outputs[i]));
      const auto it = aliases_.find(outputs[i].Get());
      if (it != aliases_.end()) {
        if (raw_output_map_[outputs[i].Get()] != out ||
            it->second.written != out) {
          return Unexpected(kLiteRtStatusErrorCompilation,
                            "Converted state output");
        }
      }
      out->setName(KeepName(OutputName(i)));
      network_->markOutput(*out);
    }
    return {};
  }

  static std::string InputName(size_t i) {
    return "input_" + std::to_string(i);
  }
  static std::string OutputName(size_t i) {
    return "output_" + std::to_string(i);
  }
  nvinfer1::INetworkDefinition& Network() { return *network_; }
  LiteRtTensor AliasOf(const Tensor& output) const {
    const auto it = aliases_.find(output.Get());
    return it == aliases_.end() ? nullptr : it->second.input;
  }
#endif

 private:
  static DataType ModeFloatType() { return DataType::kHALF; }
  bool IsOpClaimedByPriorPass(LiteRtOp op) const {
    return unlowered_ops_.count(op) != 0;
  }
  const char* KeepName(std::string name) {
    names_.push_back(std::move(name));
    return names_.back().c_str();
  }
  std::string UniqueName(std::string base) {
    return base + "_trt_" + std::to_string(next_id_++);
  }

  Expected<ITensor*> AddFloatConstant(absl::Span<const float> values, Dims dims,
                                     const std::string& name,
                                     DataType type = DataType::kFLOAT) {
    if (type != DataType::kFLOAT) {
      return Unexpected(kLiteRtStatusErrorUnsupported);
    }
    weights_.emplace_back(values.begin(), values.end());
    const nvinfer1::Weights w{type, weights_.back().data(),
                              static_cast<int64_t>(values.size())};
    auto* layer = network_->addConstant(dims, w);
    if (!layer || !layer->getOutput(0)) {
      return Unexpected(kLiteRtStatusErrorCompilation, "Constant failed");
    }
    layer->setName(KeepName(UniqueName(name)));
    return layer->getOutput(0);
  }

  Expected<ITensor*> GetTensor(const Tensor& t) {
    auto it = tensors_.find(t.Get());
    if (it != tensors_.end()) return it->second;
    LITERT_ASSIGN_OR_RETURN(auto values, t.WeightsData<float>());
    LITERT_ASSIGN_OR_RETURN(auto dims, NetworkShape(t));
    LITERT_ASSIGN_OR_RETURN(auto* out,
                            AddFloatConstant(values, dims, "weight"));
    tensors_[t.Get()] = out;
    return out;
  }

  Expected<void> SetOutputTensor(const Tensor& t, ITensor* output) {
    if (!output || !tensors_.emplace(t.Get(), output).second) {
      return Unexpected(kLiteRtStatusErrorCompilation,
                        "Missing or duplicate tensor");
    }
    return {};
  }

  Expected<ITensor*> AddCastTensor(ITensor* input, DataType type) {
    if (input->getType() == type) return input;
    auto* layer = network_->addCast(*input, type);
    if (!layer || !layer->getOutput(0)) {
      return Unexpected(kLiteRtStatusErrorCompilation, "Cast failed");
    }
    return layer->getOutput(0);
  }

  Expected<ITensor*> ReshapeTensor(ITensor* input, Dims dims) {
    auto* layer = network_->addShuffle(*input);
    if (!layer || !layer->getOutput(0)) {
      return Unexpected(kLiteRtStatusErrorCompilation, "Reshape failed");
    }
    layer->setReshapeDimensions(dims);
    if (plugin_backed_tensors_.count(input)) {
      plugin_backed_tensors_.insert(layer->getOutput(0));
    }
    return layer->getOutput(0);
  }

  Expected<ITensor*> GetFp32StateInput(const Tensor& state) {
    LITERT_ASSIGN_OR_RETURN(auto* raw, GetTensor(state));
    if (!state.IsSubgraphInput() || raw->getType() != DataType::kFLOAT) {
      return Unexpected(kLiteRtStatusErrorUnsupported, "Not an FP32 input");
    }
    return raw;
  }

  void NoteInPlaceState(const Tensor& state, const ITensor* read,
                        const Tensor& updated, ITensor* written,
                        LiteRtOp owner = nullptr) {
    const auto uses = state.Uses();
    if (state.IsSubgraphInput() && tensors_[state.Get()] == read && written &&
        uses.size() == 1 && uses[0].user.Get() == owner) {
      aliases_[updated.Get()] = {state.Get(), written};
    }
  }

#ifndef NEMOTRON_GRAPH_HOST_ONLY
  // TRT matrix products and elementwise operations require equal ranks.
  Expected<ITensor*> PadRank(ITensor* input, int rank) {
    Dims d = input->getDimensions();
    if (d.nbDims >= rank) return input;
    std::copy_backward(d.d, d.d + d.nbDims, d.d + rank);
    std::fill_n(d.d, rank - d.nbDims, 1);
    d.nbDims = rank;
    return ReshapeTensor(input, d);
  }

  Expected<void> LowerOutside(const Op& op) {
    const auto inputs = op.Inputs();
    const auto outputs = op.Outputs();
    if (inputs.empty() || !inputs[0].Get() || outputs.size() != 1 ||
        outputs[0].ElementType() != ElementType::Float32) {
      return Unexpected(kLiteRtStatusErrorUnsupported,
                        "Expected a float output");
    }
    const Tensor& out = outputs.front();
    LITERT_ASSIGN_OR_RETURN(auto* x, GetTensor(inputs[0]));
    LITERT_ASSIGN_OR_RETURN(auto dims, NetworkShape(out));
    if (op.Is(kLiteRtOpCodeTflCast)) {
      LITERT_ASSIGN_OR_RETURN(auto* y, AddCastTensor(x, DataType::kFLOAT));
      return SetOutputTensor(out, y);
    }
    if (op.Is(kLiteRtOpCodeTflReshape)) {
      LITERT_ASSIGN_OR_RETURN(auto* y, ReshapeTensor(x, dims));
      return SetOutputTensor(out, y);
    }
    if ((!op.Is(kLiteRtOpCodeTflAdd) && !op.Is(kLiteRtOpCodeTflMul) &&
         !op.Is(kLiteRtOpCodeTflFullyConnected) &&
         !op.Is(kLiteRtOpCodeTflBatchMatmul)) ||
        inputs.size() < 2 || !inputs[1].Get()) {
      return Unexpected(kLiteRtStatusErrorUnsupported,
                        "Unsupported outer op: " + std::to_string(op.Code()));
    }
    LITERT_ASSIGN_OR_RETURN(auto* w, GetTensor(inputs[1]));
    const int rank =
        std::max(x->getDimensions().nbDims, w->getDimensions().nbDims);
    LITERT_ASSIGN_OR_RETURN(x, PadRank(x, rank));
    LITERT_ASSIGN_OR_RETURN(w, PadRank(w, rank));
    if (op.Is(kLiteRtOpCodeTflAdd) || op.Is(kLiteRtOpCodeTflMul)) {
      const bool add = op.Is(kLiteRtOpCodeTflAdd);
      uint32_t activation = 0;
      const auto get_activation =
          add ? op.ctx()->get_add_fused_activation_option
              : op.ctx()->get_mul_fused_activation_option;
      LITERT_RETURN_IF_ERROR(get_activation(op.Get(), &activation));
      if (activation != 0) return Unexpected(kLiteRtStatusErrorUnsupported);
      auto* layer = network_->addElementWise(
          *x, *w, add ? nvinfer1::ElementWiseOperation::kSUM
                      : nvinfer1::ElementWiseOperation::kPROD);
      return SetOutputTensor(out, layer ? layer->getOutput(0) : nullptr);
    }
    bool adj_x = false;
    bool adj_y = true;
    if (op.Is(kLiteRtOpCodeTflBatchMatmul)) {
      LITERT_ASSIGN_OR_RETURN(
          auto opts, compiler::GetOptionsAs<compiler::BatchMatmulOptions>(
                         op.ctx(), op.Get()));
      adj_x = opts.adj_x;
      adj_y = opts.adj_y;
    } else {
      uint32_t activation = 0;
      LITERT_RETURN_IF_ERROR(
          op.ctx()->get_fully_connected_fused_activation_option(op.Get(),
                                                               &activation));
      if (activation != 0) return Unexpected(kLiteRtStatusErrorUnsupported);
    }
    const auto plan = PlanProjection(x->getDimensions(), w->getDimensions(),
                                     adj_x, adj_y);
    ITensor* y = nullptr;
    if (plan.reduction_axis >= 0) {
      LITERT_ASSIGN_OR_RETURN(x, ReshapeTensor(x, plan.x));
      LITERT_ASSIGN_OR_RETURN(w, ReshapeTensor(w, plan.w));
      auto* terms = network_->addElementWise(
          *x, *w, nvinfer1::ElementWiseOperation::kPROD);
      if (!terms || !terms->getOutput(0)) {
        return Unexpected(kLiteRtStatusErrorCompilation, "Missing dot products");
      }
      auto* reduce = network_->addReduce(
          *terms->getOutput(0), nvinfer1::ReduceOperation::kSUM,
          1U << plan.reduction_axis, /*keepDims=*/false);
      if (reduce) y = reduce->getOutput(0);
    } else {
      using Matrix = nvinfer1::MatrixOperation;
      auto* product = network_->addMatrixMultiply(
          *x, plan.adj_x ? Matrix::kTRANSPOSE : Matrix::kNONE, *w,
          plan.adj_y ? Matrix::kTRANSPOSE : Matrix::kNONE);
      if (product) y = product->getOutput(0);
    }
    if (!y) return Unexpected(kLiteRtStatusErrorCompilation, "Projection failed");
    if (inputs.size() == 3 && inputs[2].Get()) {
      LITERT_ASSIGN_OR_RETURN(auto* bias, GetTensor(inputs[2]));
      LITERT_ASSIGN_OR_RETURN(bias, PadRank(bias, rank));
      auto* add = network_->addElementWise(
          *y, *bias, nvinfer1::ElementWiseOperation::kSUM);
      if (!add || !add->getOutput(0)) {
        return Unexpected(kLiteRtStatusErrorCompilation);
      }
      y = add->getOutput(0);
    }
    if (rank != dims.nbDims) {
      LITERT_ASSIGN_OR_RETURN(y, ReshapeTensor(y, dims));
    }
    return SetOutputTensor(out, y);
  }
#endif

  struct Alias {
    LiteRtTensor input;
    ITensor* written;
  };
  std::unordered_map<LiteRtTensor, Alias> aliases_;
  std::unordered_map<LiteRtTensor, ITensor*> tensors_;
  std::unordered_map<LiteRtTensor, ITensor*> raw_output_map_;
  std::unordered_set<const ITensor*> plugin_backed_tensors_;
  std::unordered_set<LiteRtOp> unlowered_ops_;
  std::unordered_map<LiteRtOp, size_t> op_order_;
  std::deque<std::string> names_;
  int next_id_ = 0;
  std::vector<std::vector<float>> weights_;
  std::vector<std::unique_ptr<nvinfer1::IPluginV3>> owned_plugins_;
  std::unique_ptr<nvinfer1::INetworkDefinition> network_;

#include "litert/vendors/nvidia/compiler/nemotron_lowering.inc"

 public:
  static auto FindRoutes(const Subgraph& graph) {
    return FindNemotronMoeLayers(graph);
  }
  static int32_t SelectPrefetch(const int32_t* ids, int32_t count,
                                int32_t experts, const uint64_t* resident,
                                int32_t cap, int32_t* out) {
    return NemotronSelectPrefetch(ids, count, experts, resident, cap, out);
  }
};

// Myelin's MatrixMultiply rounds FP32 operands to ten mantissa bits even
// with kTF32 cleared. Emulate that choice on the host, independently of the
// GPU path. The last three projected xBC rows are observable directly as
// next convolution history, so this isolates the first projection from both
// the fused recurrence and the output projection.
float TensorFloat32(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  bits = (bits + 0x1000u) & ~0x1fffu;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

TEST(NemotronGraphTest, ProjectionPreservesFloatHistoryWithoutTensorRounding) {
  for (const char* fixture : {"prefill_t16", "prefill_t24_limited"}) {
    SCOPED_TRACE(fixture);
    auto golden = mamba2_testdata::LoadGolden(fixture);
    ASSERT_NE(golden, nullptr);
    const auto graph = golden->Graph();
    const auto ops = graph.Ops();
    const auto fc = std::find_if(ops.begin(), ops.end(), [](const Op& op) {
      return op.Is(kLiteRtOpCodeTflFullyConnected);
    });
    ASSERT_NE(fc, ops.end());
    const auto weights = fc->Input(1)->WeightsData<float>();
    ASSERT_TRUE(weights.HasValue());
    const auto& run = golden->runs.front();
    const auto& hidden = run.inputs[0];
    const auto& mask = run.inputs.back();
    const auto& history = run.outputs[1];
    const int valid = std::count(mask.begin(), mask.end(), 1.f);
    constexpr int kDepth = 64, kGate = 128, kChannels = 192, kWidth = 328;
    ASSERT_EQ(hidden.size(), golden->rows * kDepth);
    ASSERT_EQ(weights->size(), kWidth * kDepth);
    ASSERT_EQ(history.size(), 3 * kChannels);
    ASSERT_GE(valid, 3);
    const auto plan = PlanProjection(Dims{3, {1, golden->rows, kDepth}},
                                     Dims{3, {1, kWidth, kDepth}}, false, true);
    float tf32_error = 0, plan_error = 0;
    for (int i = 0; i < 3 * kChannels; ++i) {
      const int row = valid - 3 + i / kChannels;
      const int out = kGate + i % kChannels;
      float dot = 0, rounded = 0;
      for (int j = 0; j < kDepth; ++j) {
        const float x = hidden[row * kDepth + j];
        const float w = (*weights)[out * kDepth + j];
        dot = std::fma(x, w, dot);
        rounded = std::fma(TensorFloat32(x), TensorFloat32(w), rounded);
      }
      const float actual = plan.reduction_axis < 0 ? rounded : dot;
      tf32_error = std::max(tf32_error, std::abs(rounded - history[i]));
      plan_error = std::max(plan_error, std::abs(actual - history[i]));
    }
    EXPECT_GT(tf32_error, 1e-4f);  // The fixture distinguishes these paths.
    EXPECT_LE(plan_error, 1e-4f);
    EXPECT_EQ(plan.reduction_axis, 3);
    EXPECT_EQ(plan.x.d[1], golden->rows);
    EXPECT_EQ(plan.x.d[2], 1);
    EXPECT_EQ(plan.x.d[3], kDepth);
    EXPECT_EQ(plan.w.d[1], 1);
    EXPECT_EQ(plan.w.d[2], kWidth);
    EXPECT_EQ(plan.w.d[3], kDepth);
  }
}

TEST(NemotronGraphTest, ProjectionContractsTheSharedAxisAndBoundsTemporarySize) {
  const Dims lhs{3, {1, 7, 11}};
  const auto bmm = PlanProjection(lhs, Dims{3, {1, 11, 13}}, false, false);
  EXPECT_EQ(bmm.reduction_axis, 2);
  EXPECT_EQ(bmm.x.d[2], 11);
  EXPECT_EQ(bmm.x.d[3], 1);
  EXPECT_EQ(bmm.w.d[1], 1);
  EXPECT_EQ(bmm.w.d[2], 11);
  EXPECT_EQ(bmm.w.d[3], 13);
  const auto large = PlanProjection(Dims{3, {1, 1024, 512}},
                                    Dims{3, {1, 1024, 512}}, false, true);
  EXPECT_LT(large.reduction_axis, 0);
}

TEST(NemotronGraphTest, ClaimsExactlyTheRegionsBetweenProjectionPairs) {
  for (const char* name : mamba2_testdata::kCases) {
    SCOPED_TRACE(name);
    auto golden = mamba2_testdata::LoadGolden(name);
    ASSERT_NE(golden, nullptr);
    const Subgraph graph = golden->Graph();
    GraphHarness harness;
    const auto status = harness.Find(graph);
    ASSERT_TRUE(status.HasValue()) << status.Error().Message();
    ASSERT_EQ(harness.BlockCount(), golden->mixers);
    EXPECT_EQ(harness.AnchorCount(), golden->mixers);
    bool in_region = false;
    int projections = 0;
    for (const Op& op : graph.Ops()) {
      const bool projection = op.Is(kLiteRtOpCodeTflFullyConnected);
      EXPECT_EQ(harness.Absorbed(op.Get()), in_region && !projection)
          << "opcode " << op.Code() << " after projection " << projections;
      if (projection) {
        in_region = !in_region;
        ++projections;
      }
    }
    EXPECT_EQ(projections, 2 * golden->mixers);
  }
}

// Small LiteRT graphs with real use-def links, including shared tensors and
// the top-k operator's second result. No tensor names are needed for matching.
struct Graph {
  LiteRtModelT model;
  LiteRtSubgraph sg = &model.EmplaceSubgraph();

  Subgraph View() const { return Subgraph(LrtGetCompilerContext(), sg); }
  LiteRtTensor Value(std::vector<int32_t> dims,
                     LiteRtElementType type = kLiteRtElementTypeFloat32) {
    auto& t = sg->EmplaceTensor();
    t.SetType(MakeRankedTensorType(type, dims));
    return &t;
  }
  template <typename T>
  LiteRtTensor Constant(std::vector<int32_t> dims, T value) {
    auto* t = Value(dims, std::is_same_v<T, float> ? kLiteRtElementTypeFloat32
                                                   : kLiteRtElementTypeInt32);
    const std::vector<T> data(
        std::accumulate(dims.begin(), dims.end(), 1, std::multiplies<int>()),
        value);
    SetWeightsFromOwnedBuffer(
        t->Weights(),
        OwningBufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(data.data()),
                                 data.size() * sizeof(T)));
    return t;
  }
  LiteRtOp Link(LiteRtOpCode code, std::initializer_list<LiteRtTensor> inputs,
                std::initializer_list<LiteRtTensor> outputs) {
    auto& op = sg->EmplaceOp();
    op.SetOpCode(code);
    for (auto* t : inputs) litert::internal::AttachInput(t, op);
    for (auto* t : outputs) litert::internal::AttachOutput(t, op);
    tflite::BuiltinOptionsUnion opts;
    if (code == kLiteRtOpCodeTflAdd) opts.Set(tflite::AddOptionsT{});
    if (code == kLiteRtOpCodeTflMul) opts.Set(tflite::MulOptionsT{});
    if (code == kLiteRtOpCodeTflFullyConnected) {
      tflite::FullyConnectedOptionsT fc;
      fc.keep_num_dims = true;
      opts.Set(std::move(fc));
    }
    if (code == kLiteRtOpCodeTflMean) {
      tflite::ReducerOptionsT mean;
      mean.keep_dims = true;
      opts.Set(std::move(mean));
    }
    litert::internal::SetTflOptions(op, std::move(opts));
    return &op;
  }
  LiteRtTensor Apply(LiteRtOpCode code,
                     std::initializer_list<LiteRtTensor> inputs,
                     std::vector<int32_t> shape) {
    auto* output = Value(std::move(shape));
    Link(code, inputs, {output});
    return output;
  }
};

TEST(NemotronGraphTest, TracksExactRoutingAndThePrecedingResidual) {
  Graph g;
  const std::vector<int32_t> hidden{1, 3, 16};
  const std::vector<int32_t> logits{1, 3, 8};
  LiteRtTensor residual = g.Value(hidden);
  g.sg->Inputs().push_back(residual);
  auto* projection = g.Constant({16, 16}, 0.1f);
  auto* axis = g.Constant({1}, -1);
  auto* eps = g.Constant({}, 1.e-5f);
  auto* k = g.Constant({}, 2);
  auto* up = g.Constant({32, 8, 1, 16}, 0.1f);
  auto* down = g.Constant({16, 8, 1, 32}, 0.1f);
  auto* scale = g.Constant({1, 1, 1, 8}, 1.f);
  struct Route {
    LiteRtOp moe, router;
    LiteRtTensor ids, x, residual, predecessor, weight, bias;
  };
  std::vector<Route> routes;
  for (int layer = 0; layer < 3; ++layer) {
    LiteRtTensor predecessor = nullptr;
    if (layer != 0) {
      predecessor = residual;
      auto* x = g.Apply(kLiteRtOpCodeTflFullyConnected,
                        {residual, projection}, hidden);
      LiteRtTensor branch;
      if (layer == 1) {
        auto* gate = g.Apply(kLiteRtOpCodeTflLogistic, {x}, hidden);
        branch = g.Apply(kLiteRtOpCodeTflMul, {x, gate}, hidden);
      } else {
        auto* keys = g.Apply(kLiteRtOpCodeTflFullyConnected,
                             {residual, g.Constant({3, 16}, 0.1f)}, {1, 3, 3});
        auto* scores = g.Apply(kLiteRtOpCodeTflSoftmax, {keys}, {1, 3, 3});
        branch = g.Apply(kLiteRtOpCodeTflBatchMatmul, {scores, x}, hidden);
      }
      auto* delta = g.Apply(kLiteRtOpCodeTflFullyConnected,
                            {branch, projection}, hidden);
      residual = g.Apply(kLiteRtOpCodeTflAdd, {residual, delta}, hidden);
    }
    auto* square = g.Apply(kLiteRtOpCodeTflMul, {residual, residual}, hidden);
    auto* mean = g.Apply(kLiteRtOpCodeTflMean, {square, axis}, {1, 3, 1});
    auto* var = g.Apply(kLiteRtOpCodeTflAdd, {mean, eps}, {1, 3, 1});
    auto* inv = g.Apply(kLiteRtOpCodeTflRsqrt, {var}, {1, 3, 1});
    auto* unit = g.Apply(kLiteRtOpCodeTflMul, {residual, inv}, hidden);
    auto* weight = g.Constant({16}, 1.f);
    auto* x = g.Apply(kLiteRtOpCodeTflMul, {unit, weight}, hidden);
    auto* scores = g.Value(logits);
    auto* fc = g.Link(kLiteRtOpCodeTflFullyConnected,
                      {x, g.Constant({8, 16}, 0.1f)}, {scores});
    auto* probs = g.Apply(kLiteRtOpCodeTflLogistic, {scores}, logits);
    auto* bias = g.Constant({8}, 0.01f);
    auto* biased = g.Apply(kLiteRtOpCodeTflAdd, {probs, bias}, logits);
    auto* values = g.Value({1, 3, 2});
    auto* ids = g.Value({1, 3, 2}, kLiteRtElementTypeInt32);
    g.Link(kLiteRtOpCodeTflTopkV2, {biased, k}, {values, ids});
    auto* routed = g.Value(hidden);
    auto* moe = g.Link(kLiteRtOpCodeTflCustom,
                       {x, values, ids, up, up, down, scale}, {routed});
    moe->SetCustomCode("moe");
    routes.push_back({moe, fc, ids, x, residual, predecessor, weight, bias});
    residual = g.Apply(kLiteRtOpCodeTflAdd, {residual, routed}, hidden);
  }
  g.sg->Outputs().push_back(residual);

  const auto layers = GraphHarness::FindRoutes(g.View());
  ASSERT_EQ(layers.size(), routes.size());
  for (size_t i = 0; i < routes.size(); ++i) {
    SCOPED_TRACE(i);
    const auto& l = layers[i];
    EXPECT_EQ(l.index, i);
    EXPECT_EQ(l.moe_op, routes[i].moe);
    EXPECT_EQ(l.topk_indices, routes[i].ids);
    EXPECT_EQ(l.router_fc, routes[i].router);
    EXPECT_EQ(l.router_input, routes[i].x);
    EXPECT_EQ(l.residual_in, routes[i].residual);
    EXPECT_EQ(l.pre_residual_in, routes[i].predecessor);
    EXPECT_EQ(l.norm_weight, routes[i].weight);
    EXPECT_EQ(l.norm_eps, 1.e-5f);
    EXPECT_EQ(l.score_bias, routes[i].bias);
    EXPECT_EQ(l.experts, 8);
    EXPECT_EQ(l.top_k, 2);
    EXPECT_EQ(l.rows, 3);
  }
}

TEST(NemotronGraphTest, PrefetchKeepsPriorityAndExcludesResidentExperts) {
  constexpr int32_t ids[] = {-1, 65, 9, 70, 65, 63, 64, 0, 9, 69, 68};
  constexpr uint64_t resident[] = {uint64_t{1} << 63, uint64_t{1} << 1};
  std::array<int32_t, 6> out;
  for (int cap = 0; cap <= out.size(); ++cap) {
    SCOPED_TRACE(cap);
    out.fill(-1);
    const int n = GraphHarness::SelectPrefetch(
        ids, std::size(ids), 70, resident, cap, out.data());
    ASSERT_EQ(n, std::min(cap, 5));
    const std::vector<int32_t> expected{9, 64, 0, 69, 68};
    EXPECT_EQ(std::vector<int32_t>(out.begin(), out.begin() + n),
              std::vector<int32_t>(expected.begin(), expected.begin() + n));
    EXPECT_EQ(out[n], -1);
  }
  EXPECT_EQ(GraphHarness::SelectPrefetch(nullptr, 0, 70, resident, 6,
                                         out.data()), 0);
}

TEST(NemotronGraphTest, PrefetchChangesMissesButNotExactRouting) {
  constexpr float up[] = {1, -2, 3, 4, -5, 6};
  constexpr float down[] = {3, 2, -1, 7, 8, 4};
  constexpr int32_t route[] = {2, 0, 5};
  constexpr float weights[] = {0.5f, 0.375f, 0.125f};
  constexpr int32_t hints[] = {3, 2, 2, 0, 5};
  for (int cap = 0; cap <= 4; ++cap) {
    SCOPED_TRACE(cap);
    uint64_t resident = 0;
    int32_t selected[4];
    const int count = GraphHarness::SelectPrefetch(
        hints, std::size(hints), std::size(up), &resident, cap, selected);
    ASSERT_EQ(count, cap);
    std::array<float, 6> cache{};
    const auto load = [&](int id) {
      const float h = std::max(0.f, 2.f * up[id]);
      cache[id] = h * h * down[id];
      resident |= uint64_t{1} << id;
    };
    for (int i = 0; i < count; ++i) {
      ASSERT_GE(selected[i], 0);
      ASSERT_LT(selected[i], cache.size());
      load(selected[i]);
    }
    int misses = 0;
    float output = 0;
    for (size_t i = 0; i < std::size(route); ++i) {
      const int id = route[i];
      if (!(resident & (uint64_t{1} << id))) {
        load(id);
        ++misses;
      }
      output += weights[i] * cache[id];
    }
    EXPECT_EQ(misses, std::min(3, 4 - cap));
    EXPECT_EQ(output, 0.5f * -36.f + 0.375f * 12.f + 0.125f * 576.f);
  }
}

#ifndef NEMOTRON_GRAPH_HOST_ONLY
class TestLogger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kERROR) ADD_FAILURE() << message;
  }
};

struct Replay {
  cudaStream_t stream = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  ~Replay() {
    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    if (start) cudaEventDestroy(start);
    if (stop) cudaEventDestroy(stop);
    if (stream) cudaStreamDestroy(stream);
  }
};

void Measure(Replay& replay, const LiteRtNvidiaMamba2BlockShape& s) {
  ASSERT_EQ(cudaEventCreate(&replay.start), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&replay.stop), cudaSuccess);
  for (int i = 0; i < 20; ++i) {
    ASSERT_EQ(cudaGraphLaunch(replay.exec, replay.stream), cudaSuccess) << i;
  }
  std::array<float, 200> ms;
  for (size_t i = 0; i < ms.size(); ++i) {
    SCOPED_TRACE(i);
    ASSERT_EQ(cudaEventRecord(replay.start, replay.stream), cudaSuccess);
    ASSERT_EQ(cudaGraphLaunch(replay.exec, replay.stream), cudaSuccess);
    ASSERT_EQ(cudaEventRecord(replay.stop, replay.stream), cudaSuccess);
    ASSERT_EQ(cudaEventSynchronize(replay.stop), cudaSuccess);
    ASSERT_EQ(cudaEventElapsedTime(&ms[i], replay.start, replay.stop),
              cudaSuccess);
  }
  std::sort(ms.begin(), ms.end());
  const float us = 500.f * (ms[99] + ms[100]);
  std::printf("MAMBA2_PERF shape=%d,%d,%d,%d,%d rows=%d us=%.3f "
              "dtype=FP32 backend=graph\n", s.heads, s.head_dim, s.state_size,
              s.groups, s.conv_kernel, s.rows, us);
  EXPECT_LE(us, s.rows == 1 ? 250 : s.rows == 128 ? 1500 : 8000);
}

// Verify each binding independently before allocating it: a bad plugin output
// shape must fail the test, not turn into an out-of-bounds device write.
void CheckBinding(const nvinfer1::ICudaEngine& engine, const std::string& name,
                  const Tensor& tensor) {
  const auto expected = NetworkShape(tensor);
  ASSERT_TRUE(expected.HasValue());
  const auto dims = engine.getTensorShape(name.c_str());
  ASSERT_EQ(dims.nbDims, expected->nbDims);
  for (int i = 0; i < dims.nbDims; ++i) {
    ASSERT_EQ(dims.d[i], expected->d[i]) << name << " axis " << i;
  }
  ASSERT_EQ(engine.getTensorDataType(name.c_str()),
            tensor.ElementType() == ElementType::Bool ? DataType::kBOOL
                                                      : DataType::kFLOAT);
}

using Values = std::vector<std::vector<float>>;

void RunEngine(const Subgraph& graph, const GraphHarness& harness,
               nvinfer1::ICudaEngine& engine,
               const std::vector<GoldenRun>& runs, bool chain,
               const LiteRtNvidiaMamba2BlockShape* benchmark) {
  const auto inputs = graph.Inputs();
  const auto outputs = graph.Outputs();
  ASSERT_FALSE(runs.empty());
  ASSERT_EQ(runs.front().inputs.size(), inputs.size());
  ASSERT_EQ(engine.getNbIOTensors(), inputs.size() + outputs.size());
  std::unordered_map<LiteRtTensor, slot_test::Device> buffers;
  std::unordered_set<LiteRtTensor> states;
  std::vector<void*> result;
  std::vector<size_t> sizes;
  std::unique_ptr<nvinfer1::IExecutionContext> ctx(
      engine.createExecutionContext());
  ASSERT_NE(ctx, nullptr);
  for (size_t i = 0; i < inputs.size(); ++i) {
    SCOPED_TRACE(i);
    const std::string name = GraphHarness::InputName(i);
    ASSERT_NO_FATAL_FAILURE(CheckBinding(engine, name, inputs[i]));
    const auto type = inputs[i].RankedTensorType();
    ASSERT_TRUE(type.HasValue());
    const auto size = type->Layout().NumElements();
    ASSERT_TRUE(size.HasValue());
    ASSERT_EQ(*size, runs.front().inputs[i].size());
    const size_t bytes = inputs[i].ElementType() == ElementType::Bool ? 1 : 4;
    auto& device = buffers[inputs[i].Get()];
    device = slot_test::Upload(nullptr, bytes * *size);
    ASSERT_NE(device, nullptr);
    ASSERT_TRUE(ctx->setTensorAddress(name.c_str(), device.get()));
  }
  for (size_t i = 0; i < outputs.size(); ++i) {
    SCOPED_TRACE(i);
    const std::string name = GraphHarness::OutputName(i);
    ASSERT_NO_FATAL_FAILURE(CheckBinding(engine, name, outputs[i]));
    ASSERT_EQ(outputs[i].ElementType(), ElementType::Float32);
    const auto type = outputs[i].RankedTensorType();
    ASSERT_TRUE(type.HasValue());
    const auto size = type->Layout().NumElements();
    ASSERT_TRUE(size.HasValue());
    sizes.push_back(*size);
    auto* key = harness.AliasOf(outputs[i]);
    if (key) {
      ASSERT_NE(buffers.count(key), 0u);
      ASSERT_TRUE(states.insert(key).second);
      const Tensor input(LrtGetCompilerContext(), key);
      ASSERT_EQ(input.ElementType(), ElementType::Float32);
      const auto input_type = input.RankedTensorType();
      ASSERT_TRUE(input_type.HasValue());
      const auto input_size = input_type->Layout().NumElements();
      ASSERT_TRUE(input_size.HasValue());
      ASSERT_EQ(*input_size, *size);
    } else {
      key = outputs[i].Get();
      buffers[key] = slot_test::Upload(nullptr, *size * sizeof(float));
    }
    result.push_back(buffers[key].get());
    ASSERT_NE(result.back(), nullptr);
    ASSERT_TRUE(ctx->setTensorAddress(name.c_str(), result.back()));
  }
  ASSERT_EQ(states.size(), 2 * harness.BlockCount());

  Replay replay;
  ASSERT_EQ(cudaStreamCreate(&replay.stream), cudaSuccess);
  std::vector<Values> direct(runs.size(), Values(outputs.size()));
  for (bool captured : {false, true}) {
    SCOPED_TRACE(captured ? "replay" : "direct");
    if (captured) {
      ASSERT_EQ(
          cudaStreamBeginCapture(replay.stream, cudaStreamCaptureModeGlobal),
          cudaSuccess);
      const bool enqueued = ctx->enqueueV3(replay.stream);
      ASSERT_EQ(cudaStreamEndCapture(replay.stream, &replay.graph),
                cudaSuccess);
      ASSERT_TRUE(enqueued);
      ASSERT_EQ(cudaGraphInstantiate(&replay.exec, replay.graph, 0),
                cudaSuccess);
    }
    for (size_t r = 0; r < runs.size(); ++r) {
      const GoldenRun& run = runs[r];
      SCOPED_TRACE(run.name);
      ASSERT_EQ(run.inputs.size(), inputs.size());
      for (size_t i = 0; i < inputs.size(); ++i) {
        // Preserve both device-side states across the chained decode steps.
        if (chain && r && states.count(inputs[i].Get())) continue;
        const auto& data = run.inputs[i];
        ASSERT_EQ(data.size(), runs.front().inputs[i].size()) << i;
        auto* dst = buffers.at(inputs[i].Get()).get();
        if (inputs[i].ElementType() == ElementType::Bool) {
          const std::vector<uint8_t> mask(data.begin(), data.end());
          ASSERT_EQ(cudaMemcpy(dst, mask.data(), mask.size(),
                               cudaMemcpyHostToDevice), cudaSuccess) << i;
        } else {
          ASSERT_EQ(cudaMemcpy(dst, data.data(), data.size() * sizeof(float),
                               cudaMemcpyHostToDevice), cudaSuccess) << i;
        }
      }
      for (size_t o = 0; o < outputs.size(); ++o) {
        if (!harness.AliasOf(outputs[o])) {
          ASSERT_EQ(cudaMemsetAsync(result[o], 0xff, sizes[o] * sizeof(float),
                                    replay.stream), cudaSuccess) << o;
        }
      }
      if (captured) {
        ASSERT_EQ(cudaGraphLaunch(replay.exec, replay.stream), cudaSuccess);
      } else {
        ASSERT_TRUE(ctx->enqueueV3(replay.stream));
      }
      ASSERT_EQ(cudaStreamSynchronize(replay.stream), cudaSuccess);
      if (!run.outputs.empty()) ASSERT_EQ(run.outputs.size(), outputs.size());
      for (size_t o = 0; o < outputs.size(); ++o) {
        SCOPED_TRACE(o);
        std::vector<float> actual(sizes[o]);
        const size_t bytes = sizes[o] * sizeof(float);
        ASSERT_EQ(cudaMemcpy(actual.data(), result[o], bytes,
                             cudaMemcpyDeviceToHost), cudaSuccess);
        if (captured) {
          EXPECT_EQ(std::memcmp(direct[r][o].data(), actual.data(), bytes), 0);
          continue;
        }
        if (!run.outputs.empty()) ASSERT_EQ(run.outputs[o].size(), sizes[o]);
        for (size_t i = 0; i < actual.size(); ++i) {
          if (!std::isfinite(actual[i])) FAIL() << "non-finite at " << i;
          if (!run.outputs.empty()) {
            const float expected = run.outputs[o][i];
            const float tol =
                benchmark ? 1.e-4f * std::max(1.f, std::abs(expected)) : 1.e-4f;
            if (!(std::abs(actual[i] - expected) <= tol)) {
              FAIL() << "index " << i << ": " << actual[i] << " vs "
                     << expected;
            }
          }
        }
        direct[r][o] = std::move(actual);
      }
    }
  }
  if (benchmark) Measure(replay, *benchmark);
}

void BuildAndRun(const Subgraph& graph, const std::vector<GoldenRun>& runs,
                 int mixers, bool chain,
                 const Mamba2BlockMatch* region = nullptr) {
  EnsureMamba2PluginRegistered();
  TestLogger logger;
  std::unique_ptr<nvinfer1::IBuilder> builder(
      nvinfer1::createInferBuilder(logger));
  ASSERT_NE(builder, nullptr);
  GraphHarness harness;
  if (region) {
    harness.AddRegion(*region);
  } else {
    auto status = harness.Find(graph);
    ASSERT_TRUE(status.HasValue()) << status.Error().Message();
  }
  ASSERT_GT(harness.BlockCount(), 0u)
      << "No complete decomposed mixer matched in the main subgraph";
  if (mixers > 0) ASSERT_EQ(harness.BlockCount(), mixers);
  ASSERT_EQ(harness.AnchorCount(), harness.BlockCount());
  const auto lowered = harness.Lower(*builder, graph);
  ASSERT_TRUE(lowered.HasValue())
      << "Could not lower the matched graph (supported outer ops: static FP32 "
         "FC, BATCH_MATMUL, ADD, MUL, CAST, RESHAPE): "
      << lowered.Error().Message();
  std::unique_ptr<nvinfer1::IBuilderConfig> config(
      builder->createBuilderConfig());
  ASSERT_NE(config, nullptr);
  config->clearFlag(nvinfer1::BuilderFlag::kTF32);
  std::unique_ptr<nvinfer1::IHostMemory> plan(
      builder->buildSerializedNetwork(harness.Network(), *config));
  ASSERT_NE(plan, nullptr);
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(
      runtime->deserializeCudaEngine(plan->data(), plan->size()));
  ASSERT_NE(engine, nullptr);
  std::unique_ptr<nvinfer1::IEngineInspector> inspector(
      engine->createEngineInspector());
  ASSERT_NE(inspector, nullptr);
  const char* info = inspector->getEngineInformation(
      nvinfer1::LayerInformationFormat::kONELINE);
  ASSERT_NE(info, nullptr);
  const std::string layers(info);
  for (size_t i = 0; i < harness.BlockCount(); ++i) {
    EXPECT_NE(layers.find("cuda_mamba2_block_" + std::to_string(i)),
              std::string::npos) << layers;
  }
  RunEngine(graph, harness, *engine, runs, chain,
            region ? &region->shape : nullptr);
}

TEST(NemotronGraphGpuTest, SerializedExportedMixersWithAliasedStatesAndReplay) {
  for (const char* name : mamba2_testdata::kCases) {
    SCOPED_TRACE(name);
    auto golden = mamba2_testdata::LoadGolden(name);
    ASSERT_NE(golden, nullptr);
    for (const auto& run : golden->runs) ASSERT_FALSE(run.outputs.empty());
    BuildAndRun(golden->Graph(), golden->runs, golden->mixers,
                golden->rows == 1);
  }
}

std::vector<float> Sample(size_t size, std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
  std::vector<float> data(size);
  for (float& v : data) v = dist(rng);
  return data;
}

class LargeGraphTest : public ::testing::TestWithParam<int> {};

TEST_P(LargeGraphTest, LoweredRegionMatchesOracleAndReplaysInPlace) {
  constexpr int h = 128, p = 64, n = 128, groups = 8, k = 4;
  constexpr int inner = h * p;
  constexpr int c = inner + 2 * groups * n;
  constexpr int width = inner + c + h;
  const int rows = GetParam();
  Graph g;
  Mamba2BlockMatch m{};
  m.shape = {rows, h, p, n, groups, groups, k,
             rows > 1 ? kLiteRtNvidiaMamba2HasValid : 0, 1.e-5f, 0, 0, 20.f};
  m.projected = g.Value({1, rows, width});
  m.conv_state_in = g.Value({1, k - 1, c});
  m.ssm_state_in = g.Value({1, h, p, n});
  m.output = g.Value({1, rows, inner});
  m.conv_state_out = g.Value({1, k - 1, c});
  m.ssm_state_out = g.Value({1, h, p, n});
  g.sg->Inputs() = {m.projected, m.conv_state_in, m.ssm_state_in};
  g.sg->Outputs() = {m.output, m.conv_state_out, m.ssm_state_out};
  m.anchor = g.Link(kLiteRtOpCodeTflCustom,
                    {m.projected, m.conv_state_in, m.ssm_state_in},
                    {m.output, m.conv_state_out, m.ssm_state_out});
  m.members = {m.anchor};
  m.conv_reader = m.ssm_reader = m.anchor;
  std::mt19937 rng(739);
  m.conv_weight = Sample(k * c, rng);
  m.params = Sample(c + 3 * h + inner, rng);
  for (int i = c + h; i < c + 2 * h; ++i) m.params[i] -= 0.5f;
  for (int i = c + 2 * h; i < m.params.size(); ++i) m.params[i] += 1.f;
  std::vector<GoldenRun> runs(1);
  auto& run = runs.front();
  run.name = "rows" + std::to_string(rows);
  run.inputs.push_back(Sample(rows * width, rng));
  run.inputs.push_back(Sample((k - 1) * c, rng));
  run.inputs.push_back(Sample(inner * n, rng));
  if (rows > 1) {
    m.valid = g.Value({1, rows}, kLiteRtElementTypeBool);
    g.sg->Inputs().push_back(m.valid);
    litert::internal::AttachInput(m.valid, *m.anchor);
    run.inputs.emplace_back(rows, 1.f);
    run.inputs.back().back() = 0;
  }
  const auto ref = mamba2_reference::Run<double>(
      m.shape, m.Weights(), run.inputs[0].data(),
      rows > 1 ? run.inputs[3].data() : nullptr, run.inputs[1].data(),
      run.inputs[2].data());
  for (const auto* v : {&ref.output, &ref.conv_state, &ref.ssm_state}) {
    run.outputs.emplace_back(v->begin(), v->end());
  }
  BuildAndRun(g.View(), runs, 1, false, &m);
}

INSTANTIATE_TEST_SUITE_P(SequenceLengths, LargeGraphTest,
                         ::testing::Values(1, 128, 1024));

TEST(NemotronGraphGpuTest, StandaloneMixerChain) {
  const std::string path = absl::GetFlag(FLAGS_external_tflite_path);
  std::string bytes;
  if (path.empty()) {
    bytes = mamba2_testdata::GoldenBytes("chain2_decode_t1.tflite");
  } else {
    std::ifstream file(path, std::ios::binary);
    ASSERT_TRUE(file.is_open());
    bytes.assign(std::istreambuf_iterator<char>(file),
                 std::istreambuf_iterator<char>());
    ASSERT_FALSE(file.bad());
  }
  auto model = mamba2_testdata::LoadModel(bytes);
  ASSERT_NE(model, nullptr) << "Could not load a TFLite model";
  const Subgraph graph(LrtGetCompilerContext(), model->MainSubgraph());
  std::vector<GoldenRun> runs(2);
  std::mt19937 rng(149);
  for (size_t r = 0; r < runs.size(); ++r) {
    auto& run = runs[r];
    run.name = "sample" + std::to_string(r);
    for (const auto& input : graph.Inputs()) {
      const auto type = input.RankedTensorType();
      ASSERT_TRUE(type.HasValue());
      const auto size = type->Layout().NumElements();
      ASSERT_TRUE(size.HasValue());
      ASSERT_GT(*size, 0u);
      if (input.ElementType() == ElementType::Bool) {
        run.inputs.emplace_back(*size, 1.f);
        if (r) run.inputs.back().back() = 0;
      } else {
        ASSERT_EQ(input.ElementType(), ElementType::Float32);
        run.inputs.push_back(Sample(*size, rng));
      }
    }
  }
  BuildAndRun(graph, runs, /*mixers=*/0, /*chain=*/false);
}
#endif  // NEMOTRON_GRAPH_HOST_ONLY

}  // namespace
}  // namespace litert::nvidia
