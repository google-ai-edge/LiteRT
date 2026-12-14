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

#include "ml_drift_delegate/delegate/composite/hc_down_front.h"

#include <algorithm>
#include <any>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "testing/base/public/gunit.h"
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "ml_drift/common/gpu_model_util.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_tensor.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/custom_transformations.h"
#include "ml_drift_delegate/delegate/composite/hc_up_mean.h"
#include "ml_drift_delegate/delegate/composite/litert_op_selector.h"
#include "ml_drift_delegate/delegate/delegate_options.h"
#ifdef HC_METAL
#import <Metal/Metal.h>

#include "ml_drift/metal/environment.h"  // from @ml_drift
#include "ml_drift/metal/inference_context.h"  // from @ml_drift
#endif

namespace ml_drift {
namespace {
using ::litert::ml_drift::ApplyCustomTransformations;
using ::litert::ml_drift::CustomTransformationsContext;
using ::litert::ml_drift::FoldHcDownFront;
using ::litert::ml_drift::FoldHcSites;
using ::litert::ml_drift::IsHcDownFrontSeed;
using ::litert::ml_drift::IsHcSiteSeed;
using ::litert::ml_drift::LiteRtOpSelector;
using ::litert::ml_drift::MayFoldHcDownFront;
using ::litert::ml_drift::SupportsHcUpMean;
using Op = OperationType;

// The fixture of hc_up_mean_test.cc: one HC mixer after a residual update.
// kBoundary has no update (the two-dispatch RMS/scale site).
enum class Site { kRegular, kBoundary, kFinal };

struct Fixture {
  Site site = Site::kRegular;
  GraphFloat32 graph;
  Value *streams, *output, *prev, *rows, *updated, *norm, *gates, *mean, *low,
      *hidden, *normalized, *activated;
  bool trailing_copy;
  int c, r, bits;
  std::mt19937 rng{7003};
  Value* ValueOf(BHWC shape) {
    auto* v = graph.NewValue();
    v->tensor.type = DataType::kFloat32;
    v->tensor.shape = shape;
    return v;
  }
  Value* Add(Op op, std::vector<Value*> ins, BHWC shape, std::any attr = {}) {
    Node* n = graph.NewNode();
    n->operation = {ToString(op), std::move(attr)};
    for (auto* v : ins) graph.AddConsumer(n->id, v->id);
    Value* out = ValueOf(shape);
    graph.SetProducer(n->id, out->id);
    return out;
  }
  static BHWC Vec(int n) { return BHWC(1, 1, 1, n); }
  Value* Reshape(Value* v, BHWC shape) {
    return Add(Op::kReshape, {v}, shape, ReshapeAttributes{shape});
  }
  Value* Sig(Value* v) { return Add(Op::kSigmoid, {v}, v->tensor.shape); }
  Value* Slice(Value* v, int k, int n) {
    return Add(Op::kSlice, {v}, Vec(n),
               SliceAttributes{BHWC(0, 0, 0, k), BHWC(1, 1, 1, k + n),
                               BHWC(1, 1, 1, 1)});
  }
  Tensor<Linear, DataType::kFloat32> Coeff(int n) {
    Tensor<Linear, DataType::kFloat32> t;
    t.shape = Linear(n);
    for (int i = 0; i < n; ++i)
      t.data.push_back((static_cast<int>(rng() % 1024) - 512) / 1024.0f);
    return t;
  }
  Value* Fc(Value* v, int o) {
    int i = v->tensor.shape.c;
    OHWI shape(o, 1, 1, i);
    Tensor<OHWI, DataType::kFloat32> scale;
    scale.shape = OHWI(o, 1, 1, bits == 4 ? i / 32 : 1);
    for (int j = 0; j < scale.shape.DimensionsProduct(); ++j)
      scale.data.push_back((1 + rng() % 15) / (bits == 4 ? 1024.0f : 8192.0f));
    if (bits == 4) {
      FullyConnectedInt4Attributes a;
      Tensor<OHWI, DataType::kInt8> w;
      w.shape = shape;
      w.data.resize(o * i);
      for (auto& q : w.data) q = static_cast<int>(rng() % 16) - 8;
      a.weights = std::move(w);
      a.scale = std::move(scale);
      return Add(Op::kFullyConnectedInt4, {v}, Vec(o), std::move(a));
    }
    FullyConnectedInt8Attributes a;
    a.weights.shape = shape;
    a.weights.data.resize(o * i);
    for (auto& q : a.weights.data) q = static_cast<int8_t>(rng());
    a.zero_point.shape = scale.shape;
    for (int j = 0; j < o; ++j)
      a.zero_point.data.push_back(static_cast<int>(rng() % 5) - 2);
    a.scale = std::move(scale);
    return Add(Op::kFullyConnectedInt8, {v}, Vec(o), std::move(a));
  }
  Fixture(int width, int rank, int quant, Site kind = Site::kRegular,
          bool enclosed = true, bool copy = true)
      : site(kind), trailing_copy(copy), c(width), r(rank), bits(quant) {
    BHWC shape(1, 1, 4, c);
    streams = ValueOf(shape);
    rows = nullptr;
    if (site == Site::kBoundary) {
      output = prev = nullptr;
      updated = enclosed ? Add(Op::kAbs, {streams}, shape) : streams;
    } else {
      output = ValueOf(Vec(c));
      prev = ValueOf(Vec(4));
      updated = Write(streams, output, prev);
    }
    Mix();
    if (enclosed) {
      Add(Op::kMean, {mean}, Vec(1), ReduceAttributes{{Axis::kChannels}});
      if (gates)
        Add(Op::kMean, {gates}, Vec(1), ReduceAttributes{{Axis::kChannels}});
    } else if (site != Site::kBoundary) {
      graph.AddKnownGraphOutput(updated);
    }
  }

  Value* Write(Value* base, Value* sublayer, Value* write_gates) {
    rows = Reshape(write_gates, BHWC(1, 1, 4, 1));
    auto* delta = Add(Op::kMul, {sublayer, rows}, base->tensor.shape);
    return Add(Op::kAdd, {base, delta}, base->tensor.shape,
               ElementwiseAttributes{});
  }

  void Mix() {
    BHWC shape(1, 1, 4, c);
    RmsNormAttributes rms;
    rms.scale = Coeff(c);
    rms.epsilon = 1e-6f;
    norm = Add(Op::kRmsNorm, {updated}, shape, std::move(rms));
    auto* flat = Reshape(norm, Vec(4 * c));
    ElementwiseAttributes coeff;
    coeff.param = Coeff(4 * c);
    auto* scaled = Add(Op::kMul, {flat}, Vec(4 * c), std::move(coeff));
    normalized = trailing_copy ? Reshape(scaled, Vec(4 * c)) : scaled;
    hidden = Fc(normalized, site == Site::kFinal ? r : r + 4);
    low = site == Site::kFinal ? hidden : Slice(hidden, 0, r);
    auto* high = site == Site::kFinal ? nullptr : Slice(hidden, r, 4);
    auto* silu = Add(Op::kMul, {low, Sig(low)}, Vec(r));
    activated = silu;
    auto* up = Fc(silu, 4 * c);
    auto* product = Add(Op::kMul, {Sig(up), normalized}, Vec(4 * c));
    mean = Add(Op::kMean, {Reshape(product, shape)}, Vec(c),
               ReduceAttributes{{Axis::kWidth}});
    if (!high) {
      gates = nullptr;
      return;
    }
    ElementwiseAttributes factor;
    factor.param = 1.375f;
    gates = Add(Op::kMul, {Sig(high)}, Vec(4), std::move(factor));
  }
  std::vector<Value*> Inputs() const {
    if (site == Site::kBoundary) return {streams};
    return {streams, output, prev};
  }
  // The graph value the stock flat-scale dispatch writes.
  Value* Scaled() const {
    auto* flat = graph.FindConsumers(norm->id)[0];
    auto* flat_value = graph.FindOutputs(flat->id)[0];
    auto* scale = graph.FindConsumers(flat_value->id)[0];
    return graph.FindOutputs(scale->id)[0];
  }
  NodeId DownSeed() const { return graph.FindProducer(norm->id)->id; }
  NodeId UpSeed() const { return graph.FindProducer(mean->id)->id; }
};

GpuInfo ModeledGpu() {
  GpuInfo gpu;
  GetGpuInfoFromDeviceDescription("Apple M4 Max", GpuApi::kMetal, &gpu);
  gpu.metal_info.buffer_max_size = 1ull << 30;
  // Match CreateGpuInfoFromMetalDevice's 2D image and M-series thread limits.
  gpu.metal_info.image2d_max_width = gpu.metal_info.image2d_max_height = 16384;
  gpu.metal_info.max_work_group_size_x = gpu.metal_info.max_work_group_size_y =
      gpu.metal_info.max_work_group_size_z = 1024;
  return gpu;
}

int CountNamed(const GpuModel& model, const std::string& name) {
  return std::count_if(model.nodes.begin(), model.nodes.end(),
                       [&](const GpuNode& n) { return n.name == name; });
}

int WriterIndex(const GpuModel& model, ValueId id) {
  for (int i = 0; i < model.nodes.size(); ++i) {
    const auto& out = model.nodes[i].outputs;
    if (std::find(out.begin(), out.end(), id) != out.end()) return i;
  }
  return -1;
}

// The seed collection of DelegateKernel::InitializeGraphFloat32.
std::vector<NodeId> Seeds(Fixture& f, const GpuInfo& gpu,
                          const MlDriftDelegateOptions& options) {
  std::vector<NodeId> seeds;
  for (auto* n : f.graph.nodes()) {
    if (SupportsHcUpMean(options.enable_hc_up_mean_fusion, &gpu) &&
        IsHcSiteSeed(f.graph, *n))
      seeds.push_back(n->id);
    if (SupportsHcUpMean(options.enable_hc_down_front_fusion, &gpu) &&
        IsHcDownFrontSeed(f.graph, *n))
      seeds.push_back(n->id);
  }
  return seeds;
}

// A stock F16 lowering of one fixture, folded like the delegate's trial.
struct Trial {
  Fixture f;
  CreateGpuModelInfo info;
  GpuModel model;

  explicit Trial(Site site = Site::kRegular, int c = 64)
      : f(c, c == 64 ? 64 : 256, 8, site) {
    info.storage_type = TensorStorageType::kBuffer;
    info.precision = CalculationsPrecision::kF16;
  }
  void Lower(const GpuInfo& gpu) {
    LiteRtOpSelector selector(&info, &gpu);
    ASSERT_TRUE(GraphToGpuModel(f.graph, info, gpu, &model, &selector).ok());
  }
  // Dispatches removed by the fold, 0 when refused, -1 on an error.
  int Fold(const GpuInfo& gpu) {
    const int before = model.nodes.size();
    const int selected =
        FoldHcDownFront(f.graph, info, gpu, {f.DownSeed()}, &model);
    if (selected < 0) return -1;
    return selected == 0 ? 0 : before - static_cast<int>(model.nodes.size());
  }
};

TEST(HcDownFront, OptionAndDeviceGate) {
  MlDriftDelegateOptions options;
  EXPECT_TRUE(options.enable_hc_down_front_fusion);
  auto gpu = ModeledGpu();
  EXPECT_TRUE(SupportsHcUpMean(options.enable_hc_down_front_fusion, &gpu));
  options.enable_hc_down_front_fusion = false;
  EXPECT_FALSE(SupportsHcUpMean(options.enable_hc_down_front_fusion, &gpu));
  options.enable_hc_down_front_fusion = true;
  auto non_metal = gpu;
  non_metal.gpu_api = GpuApi::kOpenCl;
  EXPECT_FALSE(
      SupportsHcUpMean(options.enable_hc_down_front_fusion, &non_metal));
  gpu.apple_info.gpu_type = AppleGpu::kA14;
  EXPECT_FALSE(SupportsHcUpMean(options.enable_hc_down_front_fusion, &gpu));
}

// Off: only the up/mean seed is collected and no down-front kernel appears.
// On: both seed kinds share the list, and each fold takes only its own.
TEST(HcDownFront, OptionOnAndOff) {
  const auto gpu = ModeledGpu();
  for (bool on : {false, true}) {
    SCOPED_TRACE(on);
    Trial t;
    MlDriftDelegateOptions options;
    options.enable_hc_down_front_fusion = on;
    const auto seeds = Seeds(t.f, gpu, options);
    ASSERT_EQ(seeds.size(), on ? 2 : 1);
    t.Lower(gpu);
    ASSERT_EQ(FoldHcSites(t.f.graph, t.info, gpu, seeds, &t.model), 1);
    const auto before = t.model.nodes.size();
    EXPECT_EQ(MayFoldHcDownFront(t.f.graph, seeds, t.info), on);
    EXPECT_EQ(FoldHcDownFront(t.f.graph, t.info, gpu, seeds, &t.model),
              on ? 1 : 0);
    EXPECT_EQ(before - t.model.nodes.size(), on ? 3 : 0);
    EXPECT_EQ(CountNamed(t.model, "hc_down_front"), on ? 1 : 0);
  }
}

TEST(HcDownFront, SelectionTable) {
  for (bool buffer_only : {false, true}) {
    auto gpu = ModeledGpu();
    if (buffer_only) {
      gpu.metal_info.image2d_max_width = gpu.metal_info.image2d_max_height = 0;
      gpu.metal_info.max_work_group_size_z = 64;
    }
    for (auto site : {Site::kRegular, Site::kBoundary, Site::kFinal})
      for (int c : {64, 2048})
        for (auto p : GetCalculationsPrecisions())
          for (bool up : {false, true}) {
            SCOPED_TRACE(::testing::Message()
                         << buffer_only << "/" << int(site) << "/" << c << "/"
                         << ToString(p) << "/" << up);
            Fixture f(c, c == 64 ? 64 : 256, 8, site);
            CreateGpuModelInfo info{};
            info.storage_type = TensorStorageType::kBuffer;
            info.precision = p;
            LiteRtOpSelector selector(&info, &gpu);
            GpuModel model;
            ASSERT_TRUE(
                GraphToGpuModel(f.graph, info, gpu, &model, &selector).ok());
            if (up)
              ASSERT_EQ(FoldHcSites(f.graph, info, gpu, {f.UpSeed()}, &model),
                        1);
            ASSERT_TRUE(
                IsHcDownFrontSeed(f.graph, *f.graph.GetNode(f.DownSeed())));
            ASSERT_TRUE(MayFoldHcDownFront(f.graph, {f.DownSeed()}, info));
            const bool f16 = p == CalculationsPrecision::kF16;
            const auto before = model.nodes.size();
            ASSERT_EQ(
                FoldHcDownFront(f.graph, info, gpu, {f.DownSeed()}, &model),
                f16 ? 1 : 0);
            EXPECT_EQ(before - model.nodes.size(), !f16 ? 0
                                                   : site == Site::kBoundary
                                                       ? 1
                                                       : 3);
            EXPECT_EQ(CountNamed(model, "hc_down_front"), f16 ? 1 : 0);
            if (!f16) continue;
            auto merged = std::find_if(
                model.nodes.begin(), model.nodes.end(),
                [](const GpuNode& n) { return n.name == "hc_down_front"; });
            ASSERT_NE(merged, model.nodes.end());
            // The retained stores in stock order. The up/mean fold has moved
            // the flat store onto the trailing copy's value.
            std::vector<ValueId> outputs;
            if (site != Site::kBoundary) outputs.push_back(f.updated->id);
            outputs.push_back(up ? f.normalized->id : f.Scaled()->id);
            EXPECT_EQ(merged->outputs, outputs);
            EXPECT_EQ(WriterIndex(model, f.norm->id), -1);
            if (f.rows) EXPECT_EQ(WriterIndex(model, f.rows->id), -1);
          }
  }
}

// A chain like the real decode graph: the updated residual is also the next
// update's base. The first update subtracts and one site normalizes an ABS,
// so those two sites take only the RMS/scale merge.
TEST(HcDownFront, ChainOfMixers) {
  const auto gpu = ModeledGpu();
  for (bool up : {false, true}) {
    SCOPED_TRACE(up);
    constexpr int kMixers = 12;
    Fixture f(64, 64, 4, Site::kRegular, false);
    f.graph.FindProducer(f.updated->id)->operation.type = ToString(Op::kSub);
    for (int i = 1; i < kMixers; ++i) {
      auto* next = f.Add(Op::kAbs, {f.mean}, f.mean->tensor.shape);
      f.updated = f.Write(f.updated, next, f.gates);
      if (i == 2)
        f.updated = f.Add(Op::kAbs, {f.updated}, f.updated->tensor.shape);
      f.Mix();
    }
    f.Write(f.updated, f.mean, f.gates);
    MlDriftDelegateOptions options;
    options.enable_hc_up_mean_fusion = up;
    options.enable_hc_down_front_fusion = true;
    const auto seeds = Seeds(f, gpu, options);
    ASSERT_EQ(seeds.size(), up ? 2 * kMixers : kMixers);
    CreateGpuModelInfo info{};
    info.storage_type = TensorStorageType::kBuffer;
    info.precision = CalculationsPrecision::kF16;
    LiteRtOpSelector selector(&info, &gpu);
    GpuModel model;
    ASSERT_TRUE(GraphToGpuModel(f.graph, info, gpu, &model, &selector).ok());
    if (up) ASSERT_EQ(FoldHcSites(f.graph, info, gpu, seeds, &model), kMixers);
    const auto before = model.nodes.size();
    ASSERT_EQ(FoldHcDownFront(f.graph, info, gpu, seeds, &model), kMixers);
    EXPECT_EQ(before - model.nodes.size(), 3 * (kMixers - 2) + 2);
  }
}

// Kernel names and order: the members must be the stock dispatches, adjacent.
TEST(HcDownFront, RefusesOtherKernelsOrOrder) {
  const auto gpu = ModeledGpu();
  for (int variant = 0; variant < 4; ++variant) {
    SCOPED_TRACE(variant);
    Trial t;
    t.Lower(gpu);
    const int n = WriterIndex(t.model, t.f.norm->id);
    ASSERT_GE(n, 2);
    GpuNode observer;
    observer.gpu_operation = std::make_unique<GPUOperation>();
    switch (variant) {
      case 0:  // A dispatch between RMS and flat scale.
        t.model.nodes.insert(t.model.nodes.begin() + n + 1,
                             std::move(observer));
        break;
      case 1:  // A dispatch between the update and RMS.
        t.model.nodes.insert(t.model.nodes.begin() + n, std::move(observer));
        break;
      case 2:
        t.model.nodes[n].name = "rms_normalization";
        break;
      case 3:
        t.model.nodes[n - 1].name = "mul";
        break;
    }
    const auto before = t.model.nodes.size();
    std::vector<GPUOperation*> ops;
    for (const auto& node : t.model.nodes)
      ops.push_back(node.gpu_operation.get());
    // Without the stock update the RMS/scale pair still merges.
    const int expected = variant == 0 || variant == 2 ? 0 : 1;
    EXPECT_EQ(t.Fold(gpu), expected);
    if (expected == 0) {
      ASSERT_EQ(t.model.nodes.size(), before);
      for (int i = 0; i < ops.size(); ++i)
        EXPECT_EQ(ops[i], t.model.nodes[i].gpu_operation.get());
    }
  }
}

// Shapes: height 1 (single token) and the [1,1,4,1] gate rows.
TEST(HcDownFront, RefusesOtherShapes) {
  const auto gpu = ModeledGpu();
  {
    Trial t;
    t.Lower(gpu);
    t.f.updated->tensor.shape = t.f.norm->tensor.shape = BHWC(1, 2, 4, 64);
    EXPECT_FALSE(
        IsHcDownFrontSeed(t.f.graph, *t.f.graph.GetNode(t.f.DownSeed())));
    EXPECT_EQ(t.Fold(gpu), 0);
  }
  {
    Trial t;
    t.Lower(gpu);
    t.f.rows->tensor.shape = BHWC(1, 1, 4, 2);
    EXPECT_EQ(t.Fold(gpu), 1);
  }
}

// The constants: a C-wide RMS scale without bias and a 4C-wide F32 flat scale.
TEST(HcDownFront, RefusesOtherConstants) {
  const auto gpu = ModeledGpu();
  for (int variant = 0; variant < 3; ++variant) {
    SCOPED_TRACE(variant);
    Trial t;
    t.Lower(gpu);
    auto* rms = t.f.graph.GetNode(t.f.DownSeed());
    auto& attr = std::any_cast<RmsNormAttributes&>(rms->operation.attributes);
    auto* flat = t.f.graph.FindConsumers(t.f.norm->id)[0];
    auto* scale =
        t.f.graph.FindConsumers(t.f.graph.FindOutputs(flat->id)[0]->id)[0];
    auto& coeff =
        std::any_cast<ElementwiseAttributes&>(scale->operation.attributes);
    switch (variant) {
      case 0:
        attr.scale.reset();
        break;
      case 1:
        attr.bias = t.f.Coeff(64);
        break;
      case 2:
        coeff.param = 1.0f;
        break;
    }
    EXPECT_FALSE(IsHcDownFrontSeed(t.f.graph, *rms));
    EXPECT_EQ(t.Fold(gpu), 0);
  }
}

// Readers as in the census: the residual may have more readers; the RMS
// result, its flat view and the gate rows may not.
TEST(HcDownFront, ReadersOfRemovedAndRetainedValues) {
  const auto gpu = ModeledGpu();
  for (int variant = 0; variant < 4; ++variant) {
    SCOPED_TRACE(variant);
    Trial t;
    t.Lower(gpu);
    Value* value = variant == 0   ? t.f.updated
                   : variant == 1 ? t.f.norm
                   : variant == 2
                       ? t.f.graph.FindOutputs(
                             t.f.graph.FindConsumers(t.f.norm->id)[0]->id)[0]
                       : t.f.rows;
    t.f.Add(Op::kAbs, {value}, value->tensor.shape);
    EXPECT_EQ(t.Fold(gpu), variant == 0 ? 3 : variant == 3 ? 1 : 0);
  }
}

// No external, mutable, shared or published tensor among the removed values.
TEST(HcDownFront, RemovedValuesMustBePrivate) {
  const auto gpu = ModeledGpu();
  for (bool gate_rows : {false, true})
    for (int constraint = 0; constraint < 6; ++constraint) {
      SCOPED_TRACE(::testing::Message() << gate_rows << "/" << constraint);
      Trial t;
      t.Lower(gpu);
      Value* value = gate_rows ? t.f.rows : t.f.norm;
      const ValueId id = value->id;
      switch (constraint) {
        case 0:
          t.f.graph.AddKnownGraphOutput(value);
          break;
        case 1:
          value->tensor.ref = t.f.streams->tensor.ref = 99;
          break;
        case 2:
          t.info.external_mutable_tensors[id] = t.model.tensors.at(id);
          break;
        case 3:
          t.model.tensors.at(id).SetDataType(DataType::kFloat32);
          break;
        case 4:
          value->tensor.is_variable_input = true;
          break;
        case 5:
          t.model.output_ids_and_refs.emplace_back(id, 99);
          break;
      }
      // Without private gate rows the RMS/scale pair still merges.
      EXPECT_EQ(t.Fold(gpu), gate_rows ? 1 : 0);
    }
}

// The two retained stores must be partition tensors: they move into a
// dispatch where every member runs concurrently.
TEST(HcDownFront, RetainedStoresMustBeOwned) {
  const auto gpu = ModeledGpu();
  for (bool residual : {true, false}) {
    SCOPED_TRACE(residual);
    Trial t;
    t.Lower(gpu);
    const ValueId id = residual ? t.f.updated->id : t.f.Scaled()->id;
    t.info.external_mutable_tensors[id] = t.model.tensors.at(id);
    EXPECT_EQ(t.Fold(gpu), residual ? 1 : 0);
  }
}

TEST(HcDownFront, RefusesOtherPrecisionsAndDevices) {
  auto gpu = ModeledGpu();
  for (auto p : GetCalculationsPrecisions()) {
    Trial t;
    t.info.precision = p;
    t.Lower(gpu);
    EXPECT_EQ(t.Fold(gpu), p == CalculationsPrecision::kF16 ? 3 : 0);
  }
  Trial t;
  t.Lower(gpu);
  auto non_metal = gpu;
  non_metal.gpu_api = GpuApi::kOpenCl;
  EXPECT_EQ(t.Fold(non_metal), 0);
  gpu.apple_info.gpu_type = AppleGpu::kA14;
  EXPECT_EQ(t.Fold(gpu), 0);
}

#ifdef HC_METAL
// Every non-NaN stored value is byte-equal to the stock program; a stock NaN
// is a NaN (payload not compared). Same rule as hc_up_mean_test.cc.
bool EqualStoredWord(uint32_t a, uint32_t b, int width) {
  const uint32_t magnitude = width == 2 ? 0x7fffu : 0x7fffffffu;
  const uint32_t infinity = width == 2 ? 0x7c00u : 0x7f800000u;
  return a == b || ((a & magnitude) > infinity && (b & magnitude) > infinity);
}

using RawEdges = std::map<ValueId, std::vector<uint8_t>>;

struct MetalRun {
  Fixture graph;
  metal::InferenceContext context;
  std::vector<ValueId> stores;
  MetalRun(int c, int r, int bits, Site site) : graph(c, r, bits, site) {}

  absl::Status Init(metal::Environment* env, bool up, bool down) {
    CreateGpuModelInfo info;
    info.precision = CalculationsPrecision::kF16;
    info.storage_type = TensorStorageType::kBuffer;
    std::set<ValueId> original;
    for (auto* node : graph.graph.nodes())
      for (auto* v : graph.graph.FindOutputs(node->id)) original.insert(v->id);
    const auto& gpu = env->GetInfo();
    MlDriftDelegateOptions options;
    CustomTransformationsContext ctx;
    ctx.gpu_info = &gpu;
    ABSL_RETURN_IF_ERROR(
        ApplyCustomTransformations(&graph.graph, options, ctx));
    LiteRtOpSelector selector(&info, &gpu);
    GpuModel model;
    ABSL_RETURN_IF_ERROR(
        GraphToGpuModel(graph.graph, info, gpu, &model, &selector));
    if (up &&
        FoldHcSites(graph.graph, info, gpu, {graph.UpSeed()}, &model) != 1)
      return absl::InternalError("expected a selected up/mean site");
    if (down && FoldHcDownFront(graph.graph, info, gpu, {graph.DownSeed()},
                                &model) != 1)
      return absl::InternalError("expected a selected down-front site");
    model.input_ids_and_refs.clear();
    for (auto* v : graph.Inputs())
      model.input_ids_and_refs.emplace_back(v->id,
                                            model.input_ids_and_refs.size());
    // Extend lifetimes of the graph's stored edges without changing shaders.
    model.output_ids_and_refs.clear();
    for (const auto& node : model.nodes)
      for (auto id : node.outputs) {
        if (!original.count(id)) continue;
        model.output_ids_and_refs.emplace_back(id, stores.size());
        stores.push_back(id);
      }
    return context.InitFromGpuModel(info, &model, env);
  }

  absl::Status Execute(id<MTLCommandQueue> queue, RawEdges* results) {
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    context.EncodeWithCommandBuffer(commands);
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.status != MTLCommandBufferStatusCompleted)
      return absl::InternalError("HC Metal command failed");
    for (ValueId id : stores) {
      auto* tensor = context.GetTensor(id);
      if (!tensor) return absl::InternalError("HC output has no Metal tensor");
      TensorDescriptor desc;
      ABSL_RETURN_IF_ERROR(tensor->ToDescriptor(&desc, queue.device));
      auto bytes = desc.GetData();
      if (bytes.empty()) return absl::InternalError("empty stored tensor");
      (*results)[id].assign(bytes.begin(), bytes.end());
    }
    return absl::OkStatus();
  }

  absl::Status Run(id<MTLCommandQueue> queue,
                   const std::vector<TensorFloat32>& inputs,
                   RawEdges* results) {
    int k = 0;
    for (auto* v : graph.Inputs())
      ABSL_RETURN_IF_ERROR(context.SetInputTensor(v->id, inputs[k++]));
    return Execute(queue, results);
  }
};

void ExpectStoredBytesEqual(const RawEdges& bare, const RawEdges& fold) {
  constexpr int kWidth = 2;  // F16 stores.
  for (const auto& [id, expected] : bare) {
    auto it = fold.find(id);
    if (it == fold.end()) continue;  // Store eliminated by fusion.
    SCOPED_TRACE(::testing::Message() << "tensor " << id);
    const auto& actual = it->second;
    ASSERT_EQ(expected.size(), actual.size());
    ASSERT_EQ(expected.size() % kWidth, 0);
    if (expected == actual) continue;
    for (size_t i = 0; i < expected.size(); i += kWidth) {
      uint32_t a = 0, b = 0;
      std::memcpy(&a, expected.data() + i, kWidth);
      std::memcpy(&b, actual.data() + i, kWidth);
      ASSERT_TRUE(EqualStoredWord(a, b, kWidth))
          << "byte " << i << ": " << a << " vs " << b;
    }
  }
}

class HcDownFrontMetal : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!env.GetInfo().apple_info.IsMSeries()) GTEST_SKIP();
  }
  metal::Environment env;
};

// The merged program must keep every surviving store of the stock program,
// with and without the up/mean fold in front of it.
TEST_F(HcDownFrontMetal, StoredOutputsMatchBaseline) {
  auto queue = [env.device() newCommandQueue];
  for (Site site : {Site::kRegular, Site::kBoundary, Site::kFinal})
    for (int c : {64, 2048})
      for (int bits : {4, 8})
        for (bool up : {false, true}) {
          SCOPED_TRACE(::testing::Message()
                       << "site=" << int(site) << " C=" << c << " INT" << bits
                       << " up=" << up);
          int rank = c == 64 ? 64 : 256;
          MetalRun bare(c, rank, bits, site), fold(c, rank, bits, site);
          auto status = bare.Init(&env, up, false);
          ASSERT_TRUE(status.ok()) << status;
          status = fold.Init(&env, up, true);
          ASSERT_TRUE(status.ok()) << status;
          for (int seed : {701, 1607, 3823})
            for (float magnitude : {0x1p-17f, 1.0f, 4096.0f}) {
              SCOPED_TRACE(::testing::Message()
                           << "seed=" << seed << " magnitude=" << magnitude);
              std::mt19937 rng(seed);
              std::vector<TensorFloat32> inputs;
              for (auto* v : bare.graph.Inputs()) {
                TensorFloat32 t;
                t.shape = v->tensor.shape;
                t.data.resize(t.shape.DimensionsProduct());
                for (auto& x : t.data)
                  x = (static_cast<int>(rng() % 65536) - 32768) / 32768.f *
                      (v == bare.graph.prev ? 1.f : magnitude);
                inputs.push_back(std::move(t));
              }
              RawEdges expected, actual;
              status = bare.Run(queue, inputs, &expected);
              ASSERT_TRUE(status.ok()) << status;
              status = fold.Run(queue, inputs, &actual);
              ASSERT_TRUE(status.ok()) << status;
              // The residual and the flat scaled activation are both kept.
              if (site != Site::kBoundary)
                ASSERT_TRUE(actual.count(fold.graph.updated->id));
              ExpectStoredBytesEqual(expected, actual);
            }
        }
}
#endif
}  // namespace
}  // namespace ml_drift
