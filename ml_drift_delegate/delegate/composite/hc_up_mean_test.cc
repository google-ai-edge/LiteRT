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

#include "ml_drift_delegate/delegate/composite/hc_up_mean.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "testing/base/public/gunit.h"
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "ml_drift/common/gpu_model_util.h"  // from @ml_drift
#include "ml_drift/common/kernels/fully_connected.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_tensor.h"  // from @ml_drift
#include "ml_drift/common/task/weights_conversion.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/custom_transformations.h"
#include "ml_drift_delegate/delegate/composite/litert_op_selector.h"
#include "ml_drift_delegate/delegate/delegate_options.h"
#ifdef HC_METAL
#import <Metal/Metal.h>

#include <limits>

#include "ml_drift/metal/environment.h"  // from @ml_drift
#include "ml_drift/metal/inference_context.h"  // from @ml_drift
#include "litert/c/internal/litert_runtime_context.h"
#include "ml_drift_delegate/delegate/delegate_kernel_litert.h"
#include "ml_drift_delegate/delegate/gpu_backend_metal_litert.h"
#endif

#ifdef HC_METAL
namespace litert::ml_drift {
class HcKernelTestPeer {
 public:
  static absl::Status Open(DelegateKernel& kernel, MlDriftDelegateData& data,
                           GpuBackend& backend, ::ml_drift::GraphFloat32& graph,
                           const ::ml_drift::CreateGpuModelInfo& info,
                           ::ml_drift::NodeId seed) {
    kernel.delegate_data_ = &data;
    kernel.backend_ = &backend;
    return kernel.InitInferenceContext(nullptr, nullptr, info, &graph, {seed});
  }
};
}  // namespace litert::ml_drift
#endif

namespace ml_drift {
namespace {
using ::litert::ml_drift::ApplyCustomTransformations;
using ::litert::ml_drift::CustomTransformationsContext;
using ::litert::ml_drift::FoldHcSites;
using ::litert::ml_drift::IsHcSiteSeed;
using ::litert::ml_drift::LiteRtOpSelector;
using ::litert::ml_drift::MayFoldHcSites;
using ::litert::ml_drift::SupportsHcUpMean;
#ifdef HC_METAL
using ::litert::ml_drift::DelegateKernelLiteRt;
using ::litert::ml_drift::GpuBackendMetalLitert;
using ::litert::ml_drift::GpuInferenceContext;
using ::litert::ml_drift::HcKernelTestPeer;
using ::litert::ml_drift::MlDriftDelegateData;
#endif
using Op = OperationType;

enum class Site { kRegular, kBoundary, kFinal };

struct Fixture {
  Site site = Site::kRegular;
  GraphFloat32 graph;
  Value *streams, *output, *prev, *updated, *gates, *mean, *low, *hidden,
      *normalized, *activated;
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
    BHWC rows(1, 1, 4, c);
    streams = ValueOf(rows);
    if (site == Site::kBoundary) {
      output = prev = nullptr;
      updated = enclosed ? Add(Op::kAbs, {streams}, rows) : streams;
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
    auto* rows = Reshape(write_gates, BHWC(1, 1, 4, 1));
    auto* delta = Add(Op::kMul, {sublayer, rows}, base->tensor.shape);
    return Add(Op::kAdd, {base, delta}, base->tensor.shape,
               ElementwiseAttributes{});
  }

  void Mix() {
    BHWC rows(1, 1, 4, c);
    RmsNormAttributes rms;
    rms.scale = Coeff(c);
    rms.epsilon = 1e-6f;
    auto* norm = Add(Op::kRmsNorm, {updated}, rows, std::move(rms));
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
    mean = Add(Op::kMean, {Reshape(product, rows)}, Vec(c),
               ReduceAttributes{{Axis::kWidth}});
    if (!high) {
      gates = nullptr;
      return;
    }
    ElementwiseAttributes factor;
    factor.param = 1.375f;
    gates = Add(Op::kMul, {Sig(high)}, Vec(4), std::move(factor));
  }
  std::map<ValueId, TensorDescriptor> shared;
  void Externalize(CreateGpuModelInfo* info, const GpuInfo& gpu) {
    auto bind = [&](Node* n, TensorDescriptor d) {
      Value* v = ValueOf(d.GetBHWCShape());
      v->tensor.type = d.GetDataType();
      graph.AddConsumer(n->id, v->id);
      d.CopyWithoutData(&info->predefined[v->id]);
      shared[v->id] = std::move(d);
    };
    auto t = DeduceDataTypeFromPrecision(info->precision);
    for (auto* n : graph.nodes()) {
      if (auto* a = std::any_cast<FullyConnectedInt4Attributes>(
              &n->operation.attributes)) {
        auto& w = std::get<Tensor<OHWI, DataType::kInt8>>(a->weights);
        auto wd = GetFullyConnectedInt4WeightsDesc(gpu, w.shape, false);
        auto bytes = GetTensorDescriptorForWeightsLayout(w, wd);
        auto d = GetTensorDescriptorsForWeightsLayout(w.shape, wd)[0];
        auto raw = bytes.GetData();
        d.SetData(std::vector<uint8_t>(raw.begin(), raw.end()));
        bind(n, std::move(d));
        bind(n, ScaleOrZeroPointToTensorDesc(gpu, a->scale, t));
        w.data.clear();
        a->scale.data.clear();
      }
      if (auto* a = std::any_cast<FullyConnectedInt8Attributes>(
              &n->operation.attributes)) {
        auto wd =
            GetFullyConnectedInt8WeightsDesc(gpu, a->weights.shape, false);
        bind(n, GetTensorDescriptorForWeightsLayout(a->weights, wd));
        bind(n, ScaleOrZeroPointToTensorDesc(gpu, a->scale, t));
        Tensor<OHWI, DataType::kFloat32> z;
        z.shape = a->zero_point.shape;
        z.data.assign(a->zero_point.data.begin(), a->zero_point.data.end());
        bind(n, ScaleOrZeroPointToTensorDesc(gpu, z, t));
        a->weights.data.clear();
        a->scale.data.clear();
        a->zero_point.data.clear();
      }
    }
  }
  std::vector<Value*> Inputs() const {
    if (site == Site::kBoundary) return {streams};
    return {streams, output, prev};
  }
  std::vector<Value*> Edges() const {
    if (site == Site::kBoundary) return {gates, mean, hidden, normalized};
    // Final down can link SiLU. Its raw logit has no separate stock store.
    if (site == Site::kFinal) return {updated, mean, activated, normalized};
    return {updated, gates, mean, hidden, normalized};
  }

  absl::Status Lower(const GpuInfo& gpu, CalculationsPrecision precision,
                     GpuModel* model, bool external, bool fold) {
    MlDriftDelegateOptions options;
    options.enable_hc_up_mean_fusion = fold;
    CreateGpuModelInfo info;
    info.storage_type = TensorStorageType::kBuffer;
    info.precision = precision;
    CustomTransformationsContext ctx;
    ctx.gpu_info = &gpu;
    ABSL_RETURN_IF_ERROR(ApplyCustomTransformations(&graph, options, ctx));
    if (external) Externalize(&info, gpu);
    LiteRtOpSelector selector(&info, &gpu);
    ABSL_RETURN_IF_ERROR(GraphToGpuModel(graph, info, gpu, model, &selector));
    if (options.enable_hc_up_mean_fusion) {
      const NodeId seed = graph.FindProducer(mean->id)->id;
      if (FoldHcSites(graph, info, gpu, {seed}, model) != 1)
        return absl::InternalError("expected a selected decode site");
    }
    for (auto& [id, desc] : shared) {
      model->const_tensors[id] = std::move(desc);
      model->tensors.erase(id);
    }
    model->input_ids_and_refs.clear();
    for (auto* v : Inputs())
      model->input_ids_and_refs.emplace_back(v->id,
                                             model->input_ids_and_refs.size());
    return absl::OkStatus();
  }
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

// Every stored value that is not a NaN is byte-equal to bare main; where bare
// main stores a NaN the fold stores a NaN (payload not compared).
bool EqualStoredWord(uint32_t a, uint32_t b, int width) {
  const uint32_t magnitude = width == 2 ? 0x7fffu : 0x7fffffffu;
  const uint32_t infinity = width == 2 ? 0x7c00u : 0x7f800000u;
  return a == b || ((a & magnitude) > infinity && (b & magnitude) > infinity);
}

TEST(HcUpMean, StoredWordEquality) {
  for (int width : {2, 4}) {
    uint32_t inf = width == 2 ? 0x7c00u : 0x7f800000u;
    uint32_t sign = width == 2 ? 0x8000u : 0x80000000u;
    EXPECT_TRUE(EqualStoredWord(inf + 1, (inf + 2) | sign, width));
    EXPECT_FALSE(EqualStoredWord(inf + 1, inf, width));
    EXPECT_FALSE(EqualStoredWord(inf, inf | sign, width));
    EXPECT_FALSE(EqualStoredWord(0, sign, width));
  }
}

TEST(HcUpMean, ExternalGateCannotPassAnUnrelatedDispatch) {
  const auto gpu = ModeledGpu();
  for (bool between : {false, true}) {
    Fixture f(64, 64, 4, Site::kRegular, false);
    auto seed = f.graph.FindProducer(f.mean->id)->id;
    CreateGpuModelInfo info{};
    info.precision = CalculationsPrecision::kF16;
    info.storage_type = TensorStorageType::kBuffer;
    LiteRtOpSelector selector(&info, &gpu);
    GpuModel model;
    ASSERT_TRUE(GraphToGpuModel(f.graph, info, gpu, &model, &selector).ok());
    auto gate = std::find_if(
        model.nodes.begin(), model.nodes.end(), [&](const auto& n) {
          return n.outputs == std::vector<ValueId>{f.gates->id};
        });
    ASSERT_NE(gate, model.nodes.end());
    // A dispatch with no tensor arguments also counts. Only its position
    // changes.
    GpuNode observer;
    observer.gpu_operation = std::make_unique<GPUOperation>();
    model.nodes.insert(gate + (between ? 1 : 0), std::move(observer));
    EXPECT_EQ(FoldHcSites(f.graph, info, gpu, {seed}, &model), between ? 0 : 1);
  }
}

TEST(HcUpMean, OptionAndDeviceGate) {
  MlDriftDelegateOptions options;
  auto gpu = ModeledGpu();
  EXPECT_TRUE(SupportsHcUpMean(options.enable_hc_up_mean_fusion, &gpu));
  auto non_metal = gpu;
  non_metal.gpu_api = GpuApi::kOpenCl;
  EXPECT_FALSE(SupportsHcUpMean(options.enable_hc_up_mean_fusion, &non_metal));
  gpu.apple_info.gpu_type = AppleGpu::kA14;
  EXPECT_FALSE(SupportsHcUpMean(options.enable_hc_up_mean_fusion, &gpu));
}

TEST(HcUpMean, ParsedSeedAndExportedNormalization) {
  Fixture f(64, 64, 4);
  auto* mean = f.graph.FindProducer(f.mean->id);
  ASSERT_TRUE(IsHcSiteSeed(f.graph, *mean));
  CreateGpuModelInfo info{};
  ASSERT_TRUE(MayFoldHcSites(f.graph, {mean->id}, info));
  f.graph.AddKnownGraphOutput(f.normalized);
  EXPECT_FALSE(MayFoldHcSites(f.graph, {mean->id}, info));
  auto scaled =
      f.graph.FindInputs(f.graph.FindProducer(f.normalized->id)->id)[0];
  auto* scale = f.graph.FindProducer(scaled->id);
  std::any_cast<ElementwiseAttributes&>(scale->operation.attributes).param =
      1.0f;
  EXPECT_FALSE(IsHcSiteSeed(f.graph, *mean));
}

// The byte contract is byte-equal to a freshly built bare main program.
TEST(HcUpMean, FreshBareAndMergedPreserveNegativeZero) {
  Fixture site(64, 64, 4);
  auto* factor = site.graph.FindProducer(site.gates->id);
  std::any_cast<ElementwiseAttributes&>(factor->operation.attributes).param =
      -0.0f;
  const auto gpu = ModeledGpu();
  CreateGpuModelInfo info{};
  info.storage_type = TensorStorageType::kBuffer;
  info.precision = CalculationsPrecision::kF32;
  LiteRtOpSelector selector(&info, &gpu);
  GpuModel model;
  ASSERT_TRUE(GraphToGpuModel(site.graph, info, gpu, &model, &selector).ok());
  auto gate = [&]() -> const GPUOperation* {
    for (const auto& n : model.nodes)
      if (std::find(n.outputs.begin(), n.outputs.end(), site.gates->id) !=
          n.outputs.end())
        return n.gpu_operation.get();
    return nullptr;
  };
  auto gate_word = [](const GPUOperation& op) -> std::optional<uint32_t> {
    for (const auto& [key, arg] : op.args_.GetFloatValues()) {
      if (!arg.active || key.find("scalar") == std::string::npos) continue;
      float value = 0.5f * arg.value;  // sigmoid(0) times the bound scalar.
      uint32_t bits;
      std::memcpy(&bits, &value, sizeof(bits));
      return bits;
    }
    return std::nullopt;
  };
  ASSERT_NE(gate(), nullptr);
  auto fresh = gate_word(*gate());
  ASSERT_EQ(fresh, 0x80000000u);
  ASSERT_EQ(FoldHcSites(site.graph, info, gpu,
                        {site.graph.FindProducer(site.mean->id)->id}, &model),
            1);
  ASSERT_NE(gate(), nullptr);
  EXPECT_EQ(gate_word(*gate()), fresh);
}

class BoundConstant : public GpuSpatialTensor {
 public:
  TensorDescriptor desc;
  int Width() const override { return desc.GetBHWCShape().w; }
  int Height() const override { return desc.GetBHWCShape().h; }
  int Depth() const override { return 1; }
  int Channels() const override { return desc.GetBHWCShape().c; }
  int Slices() const override { return (Channels() + 3) / 4; }
  int Batch() const override { return desc.GetBHWCShape().b; }
  TensorDescriptor GetDescriptor() const override { return desc; }
};

enum class Bindings { kInline, kPredefined, kShared, kMutableIo };

void CheckSelection(Fixture& f, const GpuInfo& gpu, CalculationsPrecision p,
                    Bindings bindings, int sites, int expected,
                    const MlDriftDelegateOptions& options = {}) {
  CreateGpuModelInfo info{};
  info.storage_type = TensorStorageType::kBuffer;
  info.precision = p;
  CustomTransformationsContext ctx;
  ctx.gpu_info = &gpu;
  ASSERT_TRUE(ApplyCustomTransformations(&f.graph, options, ctx).ok());
  if (bindings != Bindings::kInline) f.Externalize(&info, gpu);
  std::map<ValueId, BoundConstant> constants;
  if (bindings == Bindings::kShared || bindings == Bindings::kMutableIo) {
    for (auto& [id, desc] : info.predefined) {
      constants[id].desc = desc;
      info.external_immutable_tensors.emplace(id, &constants[id]);
    }
    info.predefined.clear();
    auto bind = [&](const Value* v) {
      if (constants.count(v->id)) return;
      TensorDescriptor desc(DeduceDataTypeFromPrecision(p),
                            TensorStorageType::kBuffer, Layout::kHWC);
      desc.SetBHWCShape(v->tensor.shape);
      info.external_mutable_tensors.emplace(v->id, std::move(desc));
    };
    bind(f.updated);
    if (bindings == Bindings::kMutableIo) {
      for (auto* v : f.graph.inputs()) bind(v);
      for (auto* v : f.graph.outputs()) bind(v);
    }
  }
  std::vector<NodeId> seeds;
  if (SupportsHcUpMean(options.enable_hc_up_mean_fusion, &gpu)) {
    for (auto* n : f.graph.nodes())
      if (IsHcSiteSeed(f.graph, *n)) seeds.push_back(n->id);
  }
  ASSERT_EQ(seeds.size(), sites);
  LiteRtOpSelector selector(&info, &gpu);
  GpuModel model;
  ASSERT_TRUE(GraphToGpuModel(f.graph, info, gpu, &model, &selector).ok());
  const int selected = MayFoldHcSites(f.graph, seeds, info)
                           ? FoldHcSites(f.graph, info, gpu, seeds, &model,
                                         info.external_immutable_tensors)
                           : 0;
  EXPECT_EQ(selected, expected);
}

TEST(HcUpMean, SelectionTable) {
  for (bool buffer_only : {false, true}) {
    auto gpu = ModeledGpu();
    if (buffer_only) {
      gpu.metal_info.image2d_max_width = gpu.metal_info.image2d_max_height = 0;
      gpu.metal_info.max_work_group_size_z = 64;
    }
    for (auto site : {Site::kRegular, Site::kBoundary, Site::kFinal})
      for (int c : {64, 2048})
        for (int bits : {4, 8})
          for (auto p : GetCalculationsPrecisions()) {
            SCOPED_TRACE(::testing::Message()
                         << buffer_only << "/" << int(site) << "/" << c << "/"
                         << bits << "/" << ToString(p));
            int rank = c == 64 ? 64 : 256;
            for (auto binding : {Bindings::kInline, Bindings::kPredefined,
                                 Bindings::kShared, Bindings::kMutableIo}) {
              Fixture f(c, rank, bits, site, false);
              const int expected = binding == Bindings::kMutableIo ? 0 : 1;
              CheckSelection(f, gpu, p, binding, 1, expected);
            }
            Fixture downstream(c, rank, bits, site, false);
            downstream.Fc(downstream.mean, 32);
            if (downstream.gates)
              downstream.Add(Op::kMean, {downstream.gates}, Fixture::Vec(1),
                             ReduceAttributes{{Axis::kChannels}});
            // The final-site case is also the 12-fixture output-head row.
            CheckSelection(downstream, gpu, p, Bindings::kMutableIo, 1, 1);
          }
    auto check_chain = [&](Bindings binding,
                           const MlDriftDelegateOptions& options, int sites) {
      Fixture f(64, 64, 4, Site::kRegular, false);
      f.graph.FindProducer(f.updated->id)->operation.type = ToString(Op::kSub);
      for (int i = 1; i < 80; ++i) {
        auto* next = f.Add(Op::kAbs, {f.mean}, f.mean->tensor.shape);
        f.updated = f.Write(f.updated, next, f.gates);
        if (i == 2)
          f.updated = f.Add(Op::kAbs, {f.updated}, f.updated->tensor.shape);
        f.Mix();
      }
      f.Write(f.updated, f.mean, f.gates);
      if (binding == Bindings::kMutableIo)
        f.graph.AddKnownGraphOutput(f.updated);
      CheckSelection(f, gpu, CalculationsPrecision::kF16, binding, sites, sites,
                     options);
    };
    check_chain(Bindings::kInline, {}, 80);
    check_chain(Bindings::kMutableIo, {}, 80);
    MlDriftDelegateOptions stock;
    stock.enable_hc_up_mean_fusion = false;
    check_chain(Bindings::kMutableIo, stock, 0);
  }
}

TEST(HcUpMean, EnclosedAndExportedSites) {
  auto gpu = ModeledGpu();
  for (auto site : {Site::kRegular, Site::kBoundary, Site::kFinal})
    for (auto precision : GetCalculationsPrecisions())
      for (int bits : {4, 8})
        for (int c : {64, 2048})
          for (bool enclosed : {false, true}) {
            Fixture f(c, c == 64 ? 64 : 256, bits, site, enclosed);
            CreateGpuModelInfo info;
            info.storage_type = TensorStorageType::kBuffer;
            info.precision = precision;
            LiteRtOpSelector selector(&info, &gpu);
            GpuModel model;
            ASSERT_TRUE(
                GraphToGpuModel(f.graph, info, gpu, &model, &selector).ok());
            const auto before = model.nodes.size();
            ASSERT_EQ(
                FoldHcSites(f.graph, info, gpu,
                            {f.graph.FindProducer(f.mean->id)->id}, &model),
                1)
                << int(site) << "/" << c << "/" << bits << "/"
                << int(precision);
            EXPECT_EQ(before - model.nodes.size(),
                      site == Site::kFinal ? 3 : 5);
            for (auto& n : model.nodes) {
              if (n.name != "hc_linked_up_mean") continue;
              auto& op = *n.gpu_operation;
              auto group = op.work_group_size_;
              KernelInfo limits{};
              limits.max_work_group_size = group.x * group.y * group.z - 1;
              std::vector<GPUOperation::DispatchInfo> choices;
              op.GetPossibleDispatches(TuningType::kFast, gpu, limits,
                                       &choices);
              EXPECT_TRUE(choices.empty());
              ++limits.max_work_group_size;
              op.GetPossibleDispatches(TuningType::kFast, gpu, limits,
                                       &choices);
              ASSERT_EQ(choices.size(), 1);
              auto smaller = gpu;
              if (group.z > 1)
                smaller.metal_info.max_work_group_size_z = group.z - 1;
              else
                smaller.metal_info.max_work_group_size_y = group.y - 1;
              choices.clear();
              op.GetPossibleDispatches(TuningType::kFast, smaller, limits,
                                       &choices);
              EXPECT_TRUE(choices.empty());
            }
          }
}

TEST(HcUpMean, ChangedStoresMustBePrivate) {
  auto gpu = ModeledGpu();
  Fixture sample(64, 64, 4);
  // The normalized tensor is published early and all the other selected
  // edges below either disappear or become workgroup scratch.
  for (ValueId id = sample.updated->id + 1; id <= sample.gates->id; ++id) {
    if (id == sample.updated->id + 1 || id == sample.hidden->id ||
        id == sample.mean->id || id == sample.gates->id)
      continue;
    for (int constraint = 0; constraint < 7; ++constraint) {
      Fixture f(64, 64, 4);
      CreateGpuModelInfo info;
      info.precision = CalculationsPrecision::kF16;
      info.storage_type = TensorStorageType::kBuffer;
      GpuModel m;
      LiteRtOpSelector selector(&info, &gpu);
      ASSERT_TRUE(GraphToGpuModel(f.graph, info, gpu, &m, &selector).ok());
      auto* value = f.graph.GetValue(id);
      switch (constraint) {
        case 0:
          f.graph.AddKnownGraphOutput(value);
          break;
        case 1:
          value->tensor.ref = f.streams->tensor.ref = 99;
          break;
        case 2:
          info.external_mutable_tensors[id] = m.tensors.at(id);
          break;
        case 3:
          m.tensors.at(id).SetDataType(DataType::kFloat32);
          break;
        case 4:
          f.Add(Op::kAbs, {value}, value->tensor.shape);
          break;
        case 6:
          value->tensor.is_variable_input = true;
          break;
        case 5:
          m.output_ids_and_refs.emplace_back(id, 99);
          break;
      }
      std::vector<GPUOperation*> before;
      for (const auto& n : m.nodes) before.push_back(n.gpu_operation.get());
      EXPECT_EQ(FoldHcSites(f.graph, info, gpu,
                            {f.graph.FindProducer(f.mean->id)->id}, &m),
                0)
          << id << "/" << constraint;
      ASSERT_EQ(before.size(), m.nodes.size());
      for (int i = 0; i < before.size(); ++i)
        EXPECT_EQ(before[i], m.nodes[i].gpu_operation.get());
    }
  }
}

TEST(HcUpMean, ExternalOutputsCanOverlapInsideOneDispatch) {
  auto gpu = ModeledGpu();
  for (bool final : {false, true}) {
    Fixture f(64, 64, 4, final ? Site::kFinal : Site::kRegular, false);
    CreateGpuModelInfo info{};
    info.precision = CalculationsPrecision::kF16;
    info.storage_type = TensorStorageType::kBuffer;
    for (auto* output : f.graph.outputs()) {
      TensorDescriptor desc(DataType::kFloat16, TensorStorageType::kBuffer,
                            Layout::kHWC);
      desc.SetBHWCShape(output->tensor.shape);
      info.external_mutable_tensors.emplace(output->id, desc);
    }
    LiteRtOpSelector selector(&info, &gpu);
    GpuModel m;
    ASSERT_TRUE(GraphToGpuModel(f.graph, info, gpu, &m, &selector).ok());
    // Regular publishes two potentially overlapping outputs from concurrent
    // groups. Final publishes only the mean; the residual writer stays put.
    NodeId seed = f.graph.FindProducer(f.mean->id)->id;
    EXPECT_EQ(FoldHcSites(f.graph, info, gpu, {seed}, &m), final ? 1 : 0);
  }
}

TEST(HcUpMean, RecognizesOnlyTheStockLinkedAbs) {
  auto gpu = ModeledGpu();
  for (auto unary : {Op::kAbs, Op::kSigmoid}) {
    Fixture f(64, 64, 4, Site::kRegular, false);
    auto* sink = f.Add(unary, {f.mean}, f.mean->tensor.shape);
    CreateGpuModelInfo info{};
    info.precision = CalculationsPrecision::kF16;
    info.storage_type = TensorStorageType::kBuffer;
    LiteRtOpSelector sel(&info, &gpu);
    GpuModel m;
    ASSERT_TRUE(GraphToGpuModel(f.graph, info, gpu, &m, &sel).ok());
    NodeId seed = f.graph.FindProducer(f.mean->id)->id;
    EXPECT_EQ(FoldHcSites(f.graph, info, gpu, {seed}, &m),
              unary == Op::kAbs ? 1 : 0);
    const auto& last = m.nodes.back();
    EXPECT_NE(std::find(last.outputs.begin(), last.outputs.end(), sink->id),
              last.outputs.end());
    if (unary == Op::kAbs) {
      EXPECT_NE(last.gpu_operation->code_.find("fabs("), std::string::npos);
    }
  }
}

TEST(HcUpMean, RefusedNeighborKeepsEveryStockDispatch) {
  Fixture f(64, 64, 4);
  NodeId selected = f.graph.FindProducer(f.mean->id)->id;
  Value* other = f.updated =
      f.Add(Op::kAbs, {f.streams}, f.streams->tensor.shape);
  f.Mix();
  f.graph.AddKnownGraphOutput(f.normalized);
  auto gpu = ModeledGpu();
  CreateGpuModelInfo info;
  info.precision = CalculationsPrecision::kF16;
  info.storage_type = TensorStorageType::kBuffer;
  LiteRtOpSelector selector(&info, &gpu);
  GpuModel m;
  ASSERT_TRUE(GraphToGpuModel(f.graph, info, gpu, &m, &selector).ok());
  std::vector<GPUOperation*> before;
  for (auto& n : m.nodes)
    if (n.outputs.front() >= other->id) before.push_back(n.gpu_operation.get());
  ASSERT_EQ(FoldHcSites(f.graph, info, gpu,
                        {selected, f.graph.FindProducer(f.mean->id)->id}, &m),
            1);
  std::vector<GPUOperation*> after;
  for (auto& n : m.nodes)
    if (n.outputs.front() >= other->id) after.push_back(n.gpu_operation.get());
  EXPECT_EQ(before, after);
}

TEST(HcUpMean, PublishedStockRmsAndReshapeStoresAreRetained) {
  Fixture f(64, 64, 4, Site::kRegular, false, false);
  auto* norm = f.graph.GetValue(f.updated->id + 1);
  for (auto* v : {norm, f.normalized}) f.graph.AddKnownGraphOutput(v);
  auto gpu = ModeledGpu();
  CreateGpuModelInfo info;
  info.storage_type = TensorStorageType::kBuffer;
  info.precision = CalculationsPrecision::kF16;
  GpuModel model;
  LiteRtOpSelector selector(&info, &gpu);
  ASSERT_TRUE(GraphToGpuModel(f.graph, info, gpu, &model, &selector).ok());
  auto writers = [&] {
    std::map<ValueId, GPUOperation*> result;
    for (auto& n : model.nodes)
      for (auto id : n.outputs)
        if (id == norm->id || id == f.normalized->id)
          result[id] = n.gpu_operation.get();
    return result;
  };
  const auto before = writers();
  ASSERT_EQ(before.size(), 2);
  EXPECT_EQ(FoldHcSites(f.graph, info, gpu,
                        {f.graph.FindProducer(f.mean->id)->id}, &model),
            1);
  EXPECT_EQ(writers(), before);
}
#ifdef HC_METAL
using RawEdges = std::map<ValueId, std::vector<uint8_t>>;
enum class Segment { kFull, kThroughNormalized, kAfterNormalized };

struct MetalRun {
  Fixture graph;
  metal::InferenceContext context;
  std::vector<ValueId> stores;
  MetalRun(int c, int r, int bits, Site site = Site::kRegular,
           bool enclosed = false)
      : graph(c, r, bits, site, enclosed) {}

  absl::Status Init(metal::Environment* env, CalculationsPrecision precision,
                    bool external, bool fold,
                    Segment segment = Segment::kFull) {
    CreateGpuModelInfo info;
    info.precision = precision;
    info.storage_type = TensorStorageType::kBuffer;
    std::set<ValueId> original{graph.updated->id, graph.normalized->id,
                               graph.mean->id, graph.hidden->id,
                               graph.activated->id};
    if (graph.gates) original.insert(graph.gates->id);
    for (auto* node : graph.graph.nodes())
      for (auto* v : graph.graph.FindOutputs(node->id)) original.insert(v->id);
    GpuModel model;
    ABSL_RETURN_IF_ERROR(
        graph.Lower(env->GetInfo(), precision, &model, external, fold));
    auto split = std::find_if(
        model.nodes.begin(), model.nodes.end(), [&](const auto& n) {
          return std::find(n.outputs.begin(), n.outputs.end(),
                           graph.normalized->id) != n.outputs.end();
        });
    if (split == model.nodes.end())
      return absl::InternalError("missing normalized writer");
    ++split;
    if (segment == Segment::kThroughNormalized) {
      model.nodes.erase(split, model.nodes.end());
    } else if (segment == Segment::kAfterNormalized) {
      model.nodes.erase(model.nodes.begin(), split);
      model.input_ids_and_refs = {{graph.normalized->id, 0}};
    }
    // Extend lifetimes of the graph's stored edges without changing the
    // shaders.
    model.output_ids_and_refs.clear();
    for (const auto& node : model.nodes)
      for (auto id : node.outputs) {
        if (!original.count(id) || (segment == Segment::kThroughNormalized &&
                                    id != graph.normalized->id))
          continue;
        model.output_ids_and_refs.emplace_back(id, stores.size());
        stores.push_back(id);
      }
    for (auto* v : graph.Edges()) {
      bool required =
          segment == Segment::kFull ||
          (segment == Segment::kThroughNormalized && v == graph.normalized) ||
          (segment == Segment::kAfterNormalized && v != graph.normalized &&
           v != graph.updated);
      if (required &&
          std::find(stores.begin(), stores.end(), v->id) == stores.end())
        return absl::InternalError("missing comparison edge");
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

  absl::Status RunTail(id<MTLCommandQueue> queue,
                       const std::vector<uint8_t>& bytes, RawEdges* results) {
    auto* t = context.GetTensor(graph.normalized->id);
    if (!t || t->GetStorageType() != TensorStorageType::kBuffer ||
        t->GetMemorySizeInBytes() != bytes.size())
      return absl::InternalError("incompatible flat normalized buffer");
    ABSL_RETURN_IF_ERROR(t->WriteData(queue, bytes.data(), true));
    return Execute(queue, results);
  }
};

void ExpectStoredBytesEqual(const RawEdges& bare, const RawEdges& fold,
                            CalculationsPrecision precision) {
  const int width = precision == CalculationsPrecision::kF32 ? 4 : 2;
  for (const auto& [id, expected] : bare) {
    auto it = fold.find(id);
    if (it == fold.end()) continue;  // Store eliminated by fusion.
    SCOPED_TRACE(::testing::Message() << "tensor " << id);
    const auto& actual = it->second;
    ASSERT_EQ(expected.size(), actual.size());
    ASSERT_EQ(expected.size() % width, 0);
    if (expected == actual) continue;
    for (size_t i = 0; i < expected.size(); i += width) {
      uint32_t a = 0, b = 0;
      std::memcpy(&a, expected.data() + i, width);
      std::memcpy(&b, actual.data() + i, width);
      ASSERT_TRUE(EqualStoredWord(a, b, width))
          << "byte " << i << ": " << a << " vs " << b;
    }
  }
}

class HcUpMeanMetal : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!env.GetInfo().apple_info.IsMSeries()) GTEST_SKIP();
  }
  metal::Environment env;
};

TEST_F(HcUpMeanMetal, SelectedSitePropagatesProgramCacheDupError) {
  Fixture f(64, 64, 4);
  const auto seed = f.graph.FindProducer(f.mean->id)->id;
  CreateGpuModelInfo info{};
  info.precision = CalculationsPrecision::kF16;
  info.storage_type = TensorStorageType::kBuffer;
  const auto& gpu = env.GetInfo();
  LiteRtOpSelector selector(&info, &gpu);
  GpuModel model;
  ASSERT_TRUE(GraphToGpuModel(f.graph, info, gpu, &model, &selector).ok());
  ASSERT_TRUE(MayFoldHcSites(f.graph, {seed}, info));
  ASSERT_EQ(FoldHcSites(f.graph, info, gpu, {seed}, &model), 1);

  LiteRtRuntimeContext runtime{};
  GpuBackendMetalLitert backend(&env, kGpuDelegateWaitTypePassive,
                                [env.device() newCommandQueue], &runtime);
  MlDriftDelegateData data{};
  data.options = std::make_unique<MlDriftDelegateOptions>();
  data.options->enable_hc_up_mean_fusion = true;
  data.options->convert_weights_on_gpu = false;
  data.options->serialize_program_cache = true;
  data.options->cache_compiled_programs_only = false;
  data.options->program_cache_fd = std::numeric_limits<int>::max();
  data.model_token = "selected";
  DelegateKernelLiteRt kernel(&runtime);
  auto status =
      HcKernelTestPeer::Open(kernel, data, backend, f.graph, info, seed);
  EXPECT_EQ(status.code(), absl::StatusCode::kInternal);
  EXPECT_EQ(status.message(), "Failed to duplicate program cache fd");
}

TEST_F(HcUpMeanMetal, BackendMetricsCountOnlySharedPool) {
  LiteRtRuntimeContext runtime{};
  GpuBackendMetalLitert backend(&env, kGpuDelegateWaitTypePassive,
                                [env.device() newCommandQueue], &runtime);
  auto build =
      [&](bool share,
          bool fold) -> absl::StatusOr<std::unique_ptr<GpuInferenceContext>> {
    Fixture site(64, 64, 4);
    CreateGpuModelInfo info{};
    info.storage_type = TensorStorageType::kBuffer;
    info.precision = CalculationsPrecision::kF16;
    GpuModel model;
    // Materialize the resident projection tensors in the model's constant pool.
    ABSL_RETURN_IF_ERROR(site.Lower(env.GetInfo(), info.precision, &model,
                                    /*external=*/true, fold));
    return backend.CreateInferenceContext(info, model, nullptr, share);
  };
  auto shared = build(true, true);
  ASSERT_TRUE(shared.ok()) << shared.status();
  const auto i = backend.memory_manager().GetIntermediateTensorsSize();
  const auto c = backend.memory_manager().GetConstantTensorsSize();
  ASSERT_GT(i, 0u);
  ASSERT_GT(c, 0u);
  auto check = [&]() {
    EXPECT_EQ(backend.GetSizeOfMemoryAllocatedForIntermediateTensors().value(),
              i);
    EXPECT_EQ(backend.GetSizeOfMemoryAllocatedForConstantTensors().value(), c);
  };
  check();
  auto first = build(false, false);
  ASSERT_TRUE(first.ok()) << first.status();
  check();
  auto second = build(false, true);
  ASSERT_TRUE(second.ok()) << second.status();
  check();
  first->reset();
  check();
  second->reset();
  check();
}

void CheckStoredBytes(metal::Environment* env, bool diagnose) {
  auto queue = [env->device() newCommandQueue];
  for (Site site : {Site::kRegular, Site::kBoundary, Site::kFinal})
    for (int c : {64, 2048})
      for (int bits : {4, 8})
        for (bool external : {false, true})
          for (auto p : GetCalculationsPrecisions()) {
            SCOPED_TRACE(::testing::Message()
                         << "site=" << int(site) << " C=" << c << " INT" << bits
                         << " resident=" << external << " " << ToString(p));
            int rank = c == 64 ? 64 : 256;
            MetalRun bare(c, rank, bits, site), fold(c, rank, bits, site);
            auto segment =
                diagnose ? Segment::kThroughNormalized : Segment::kFull;
            auto status = bare.Init(env, p, external, false, segment);
            ASSERT_TRUE(status.ok()) << status;
            status = fold.Init(env, p, external, true, segment);
            ASSERT_TRUE(status.ok()) << status;
            std::unique_ptr<MetalRun> fold_tail;
            std::unique_ptr<MetalRun> bare_tail;
            if (diagnose) {
              bare_tail = std::make_unique<MetalRun>(c, rank, bits, site);
              status = bare_tail->Init(env, p, external, false,
                                       Segment::kAfterNormalized);
              ASSERT_TRUE(status.ok()) << status;
              fold_tail = std::make_unique<MetalRun>(c, rank, bits, site);
              status = fold_tail->Init(env, p, external, true,
                                       Segment::kAfterNormalized);
              ASSERT_TRUE(status.ok()) << status;
            }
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
                RawEdges expected, actual, extra;
                status = bare.Run(queue, inputs, &expected);
                ASSERT_TRUE(status.ok()) << status;
                status = fold.Run(queue, inputs, &actual);
                ASSERT_TRUE(status.ok()) << status;
                // A prefix mismatch must still run the matched-input tail.
                ExpectStoredBytesEqual(expected, actual, p);
                if (diagnose) {
                  RawEdges reference_tail;
                  const auto& normalized =
                      expected.at(bare.graph.normalized->id);
                  status =
                      bare_tail->RunTail(queue, normalized, &reference_tail);
                  ASSERT_TRUE(status.ok()) << status;
                  status = fold_tail->RunTail(queue, normalized, &extra);
                  ASSERT_TRUE(status.ok()) << status;
                  ExpectStoredBytesEqual(reference_tail, extra, p);
                }
              }
          }
}

TEST_F(HcUpMeanMetal, StoredOutputsMatchBaseline) {
  CheckStoredBytes(&env, false);
}

TEST_F(HcUpMeanMetal, NormalizedWriterAndMatchedTails) {
  CheckStoredBytes(&env, true);
}

// Write physical words directly so an input upload cannot canonicalize a NaN.
TEST_F(HcUpMeanMetal, NanWitnessAndSignedStores) {
  auto queue = [env.device() newCommandQueue];
  for (auto p : GetCalculationsPrecisions()) {
    SCOPED_TRACE(ToString(p));
    const int width = p == CalculationsPrecision::kF32 ? 4 : 2;
    const uint32_t inf = width == 4 ? 0x7f800000u : 0x7c00u;
    const uint32_t sign = width == 4 ? 0x80000000u : 0x8000u;
    const uint32_t quiet = width == 4 ? 0x00400000u : 0x0200u;
    const uint32_t one = width == 4 ? 0x3f800000u : 0x3c00u;
    MetalRun bare(64, 64, 4, Site::kRegular, true);
    MetalRun fold(64, 64, 4, Site::kRegular, true);
    for (auto* arm : {&bare, &fold}) {
      auto status = arm->Init(&env, p, false, arm == &fold);
      ASSERT_TRUE(status.ok()) << status;
    }
    for (bool witness : {true, false}) {
      RawEdges a, b;
      for (auto* arm : {&bare, &fold}) {
        for (auto* v : arm->graph.Inputs()) {
          auto* t = arm->context.GetTensor(v->id);
          ASSERT_NE(t, nullptr);
          ASSERT_EQ(t->GetMemorySizeInBytes(),
                    width * v->tensor.shape.DimensionsProduct());
          std::vector<uint8_t> data(t->GetMemorySizeInBytes());
          for (size_t i = 0; i < data.size() / width; ++i) {
            uint32_t word = 0;
            if (witness) {
              if (v == arm->graph.streams && i == 35) word = inf | quiet | 1;
              if (v == arm->graph.output && i == 9) word = inf | quiet | 2;
            } else if (v == arm->graph.prev) {
              word = one;
            } else if (v == arm->graph.output) {
              word = sign;
            } else {
              word = i == 0 ? inf : i == 1 ? inf | sign : sign;
            }
            std::memcpy(data.data() + i * width, &word, width);
          }
          ASSERT_TRUE(t->WriteData(queue, data.data(), true).ok());
        }
        auto status = arm->Execute(queue, arm == &bare ? &a : &b);
        ASSERT_TRUE(status.ok()) << status;
      }
      if (witness) {
        uint32_t normalized = 0;
        std::memcpy(&normalized, a.at(bare.graph.normalized->id).data(), width);
        EXPECT_GT(normalized & (sign - 1), inf);
      } else {
        const auto& bytes = a.at(bare.graph.updated->id);
        for (int i = 0; i < 3; ++i) {
          uint32_t word = 0;
          std::memcpy(&word, bytes.data() + i * width, width);
          EXPECT_EQ(word, i == 0 ? inf : i == 1 ? (inf | sign) : sign);
        }
      }
      ExpectStoredBytesEqual(a, b, p);
    }
  }
}
#endif
}  // namespace
}  // namespace ml_drift
