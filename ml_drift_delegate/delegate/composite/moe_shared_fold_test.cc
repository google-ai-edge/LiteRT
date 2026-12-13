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
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "testing/base/public/gunit.h"
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "ml_drift/common/access_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_generated.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_util.h"  // from @ml_drift
#include "ml_drift/common/kernel_info.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_tensor.h"  // from @ml_drift
#include "ml_drift/common/task/testing_util.h"  // from @ml_drift
#include "ml_drift/common/task/tuning_type.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/glu_parser.h"
#include "ml_drift_delegate/delegate/composite/ir/litert_op_selector.h"
#include "ml_drift_delegate/delegate/composite/litert_op_selector.h"
#include "ml_drift_delegate/delegate/composite/moe_experts_kernel.h"
#include "ml_drift_delegate/delegate/composite/moe_experts_parser.h"
#include "ml_drift_delegate/delegate/composite/moe_partition_cache_test_util.h"
#include "ml_drift_delegate/delegate/composite/moe_shared_expert.h"
#include "ml_drift_delegate/delegate/delegate_options.h"
#include "tflite/array.h"
#include "tflite/c/common.h"
#include "tflite/delegates/serialization.h"

#ifndef MOE_EXECUTE_METAL
#include <cstdio>
#include <memory>

#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "ml_drift/common/ir_model_util.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/ir/moe_experts_parser.h"
#include "ml_drift_delegate/delegate/serialization_program_cache/serialization_program_cache.h"
#endif

#ifdef MOE_EXECUTE_METAL
#include "ml_drift_delegate/delegate/gpu_backend_metal.h"
#include "ml_drift/metal/inference_context.h"  // from @ml_drift
#include "ml_drift/metal/metal_device.h"  // from @ml_drift
#include "ml_drift/metal/metal_spatial_tensor.h"  // from @ml_drift
#include "ml_drift/metal/testing/test_util.h"  // from @ml_drift
#endif

namespace litert::ml_drift::testing {
namespace {

using ::ml_drift::BHWC;
using ::ml_drift::CalculationsPrecision;
using ::ml_drift::GpuModel;
using ::ml_drift::TensorFloat32;

struct Fixture {
  int h, k, block;
  bool raw;
  bool int8_shared = false;
  bool per_row = false;
};

inline ::ml_drift::GpuInfo ModeledM4() {
  ::ml_drift::GpuInfo gpu;
  ::ml_drift::GetGpuInfoFromDeviceDescription("Apple M4 Max",
                                              ::ml_drift::GpuApi::kMetal, &gpu);
  gpu.metal_info.buffer_max_size = 1ull << 30;
  gpu.metal_info.max_work_group_size_x = gpu.metal_info.max_work_group_size_y =
      1024;
  gpu.metal_info.max_work_group_size_z = 64;
  return gpu;
}

::ml_drift::GpuInfo ModeledAdreno(::ml_drift::GpuApi api) {
  ::ml_drift::GpuInfo gpu;
  ::ml_drift::GetGpuInfoFromDeviceDescription("Adreno 640", api, &gpu);
  gpu.opencl_info.compute_units_count = 8;
  gpu.opencl_info.max_work_group_size_x =
      gpu.opencl_info.max_work_group_size_y =
          gpu.opencl_info.max_work_group_total_size = 256;
  gpu.opencl_info.max_work_group_size_z = 64;
  gpu.opencl_info.image2d_max_width = gpu.opencl_info.image2d_max_height =
      16384;
  gpu.opencl_info.max_allocation_size = gpu.opencl_info.buffer_max_size = 1ull
                                                                          << 30;
  gpu.webgpu_info.max_storage_buffer_binding_size =
      gpu.webgpu_info.max_buffer_size = 1ull << 30;
  return gpu;
}

// Graph lowering asks shared-manager objects for their descriptors.
class ManagerTensor : public ::ml_drift::GpuSpatialTensor {
 public:
  explicit ManagerTensor(::ml_drift::TensorDescriptor desc)
      : desc_(std::move(desc)) {}
  int Width() const override { return desc_.GetBHWCShape().w; }
  int Height() const override { return desc_.GetBHWCShape().h; }
  int Depth() const override { return 1; }
  int Channels() const override { return desc_.GetBHWCShape().c; }
  int Slices() const override { return (Channels() + 3) / 4; }
  int Batch() const override { return desc_.GetBHWCShape().b; }
  ::ml_drift::TensorDescriptor GetDescriptor() const override { return desc_; }

 private:
  ::ml_drift::TensorDescriptor desc_;
};

// The FC parser exposes shared packed weights and their independently bound
// block scales. Their Value::tensor.ref still identifies the model tensor.
struct SharedGraph {
  using Node = ::ml_drift::Node;
  using Value = ::ml_drift::Value;
  using Type = ::ml_drift::DataType;
  using Op = ::ml_drift::OperationType;

  Value* NewValue(int channels, Type type = Type::kFloat32) {
    auto* v = graph.NewValue();
    v->tensor.shape = ::ml_drift::BHWC(1, 1, 1, channels);
    v->tensor.type = type;
    return v;
  }

  Node* Add(const std::string& type, std::initializer_list<Value*> inputs,
            std::initializer_list<Value*> outputs) {
    auto* node = graph.NewNode();
    node->operation.type = type;
    for (auto* v : inputs) graph.AddConsumer(node->id, v->id);
    for (auto* v : outputs) graph.SetProducer(node->id, v->id);
    return node;
  }

  MlDriftDelegateOptions options{.enable_moe_decode_fusion = true};
  ::ml_drift::GraphFloat32 graph;
  Value* hidden;
  Value* logits = nullptr;
  Node* moe;
  Value* output;
  TfLiteTensor tensors[5]{};
  // Prefix inputs and the private values their producers write.
  absl::flat_hash_map<::ml_drift::ValueId, ::ml_drift::ValueId> stored_inputs;

  void AddInputProducer(Value* v) {
    auto* input = NewValue(v->tensor.shape.c, v->tensor.type);
    Add(ToString(Op::kAbs), {input}, {v});
    stored_inputs.emplace(input->id, v->id);
  }

  Value* StoredInput(Value* v) {
    auto it = stored_inputs.find(v->id);
    return it == stored_inputs.end() ? v : graph.GetValue(it->second);
  }
  std::set<::ml_drift::ValueId> constants;
  absl::flat_hash_map<int, int> fc_weights;
  std::array<tflite::IntArrayUniquePtr, 4> dims;
  TfLiteContext context{};
  TfLiteBlockwiseQuantization quant[2]{};
  TfLiteAffineQuantization affine[2]{};
  std::array<tflite::FloatArrayUniquePtr, 2> scales;
  std::array<tflite::IntArrayUniquePtr, 2> zero_points;
  std::array<Value*, 2> scale_inputs{}, zero_point_inputs{};
  Value* dot;
  Value* weighted;
  Value* joined;
  Value* shared_hidden;
  Value* shared_down;
  Value* row;
  std::set<::ml_drift::ValueId> linear_scales;
  bool prepare_private_weights;
  SharedGraph(Fixture f, int experts, int routes, bool connected = false,
              bool external_routes = false, bool cap_softmax = false)
      : hidden(NewValue(f.h)),
        prepare_private_weights(!f.raw && !external_routes) {
    // The layer reads an upstream activation. Keep its producer in the
    // selection graph, then feed the stored activation to the device replay.
    AddInputProducer(hidden);
    auto* ids = NewValue(routes, Type::kInt32);
    auto* weights = NewValue(routes);
    if (!connected) {
      AddInputProducer(ids);
      if (!external_routes) AddInputProducer(weights);
    }
    for (int i = 0; i < 2; ++i) {
      const int in = i == 0 ? f.h : f.k;
      const int out = i == 0 ? 2 * f.k : f.h;
      quant[i].blocksize = f.block;
      quant[i].scale = 2 + i;
      quant[i].zero_point = kTfLiteOptionalTensor;
      dims[i] = tflite::BuildTfLiteArray({out, in});
      tensors[i].dims = dims[i].get();
      tensors[i].type = kTfLiteInt4;
      tensors[i].quantization = {kTfLiteBlockwiseQuantization, &quant[i]};
      dims[2 + i] = tflite::BuildTfLiteArray({out, in / f.block});
      tensors[2 + i].dims = dims[2 + i].get();
      tensors[2 + i].type = kTfLiteFloat16;
    }
    context.tensors = tensors;
    context.tensors_size = 5;
    tensors[4].type = kTfLiteFloat16;
    auto dense = [&](Value* x, int n, int ref) {
      int width = x->tensor.shape.c;
      if (f.int8_shared) {
        // The FC parser expands a deduplicated zero point to one per row.
        ::ml_drift::FullyConnectedInt8Attributes a;
        a.weights.shape = ::ml_drift::OHWI(n, 1, 1, width);
        a.scale.shape = a.zero_point.shape = ::ml_drift::OHWI(n, 1, 1, 1);
        a.scale.data.resize(n);
        for (int o = 0; o < n; ++o)
          a.scale.data[o] = (17 + o % 31) * 0.0002491f;
        a.zero_point.data.resize(n, 0);
        scales[ref] = tflite::BuildTfLiteArray(a.scale.data);
        zero_points[ref] = tflite::BuildTfLiteArray({0});
        affine[ref].scale = scales[ref].get();
        affine[ref].zero_point = zero_points[ref].get();
        tensors[ref].type = kTfLiteInt8;
        tensors[ref].quantization = {kTfLiteAffineQuantization, &affine[ref]};
        auto* w = NewValue(n * width, Type::kUint8);
        w->tensor.ref = ref;
        auto* sc = NewValue(n);
        auto* zp = NewValue(n);
        linear_scales.insert({sc->id, zp->id});
        scale_inputs[ref] = sc;
        zero_point_inputs[ref] = zp;
        auto* y = NewValue(n);
        y->tensor.ref = 10 + ref;
        fc_weights.emplace(y->tensor.ref, ref);
        for (auto* v : {w, sc, zp}) constants.insert(v->id);
        Add(ToString(Op::kFullyConnectedInt8), {x, w, sc, zp}, {y})
            ->operation.attributes = std::move(a);
        return y;
      }
      auto* w = NewValue(n * width / 2, Type::kUint8);
      w->tensor.ref = ref;
      int blocks = width / f.block;
      auto* scale = NewValue(n);
      if (blocks == 1)
        linear_scales.insert(scale->id);
      else
        scale->tensor.shape = BHWC(1, 1, n / 4, 4 * blocks);
      auto* y = NewValue(n);
      y->tensor.ref = 10 + ref;
      fc_weights.emplace(y->tensor.ref, ref);
      for (auto* v : {w, scale}) constants.insert(v->id);
      auto* fc = Add(ToString(Op::kFullyConnectedInt4), {x, w, scale}, {y});
      ::ml_drift::FullyConnectedInt4Attributes a;
      ::ml_drift::Tensor<::ml_drift::OHWI, Type::kInt4> weights;
      weights.shape = ::ml_drift::OHWI(n, 1, 1, width);
      a.weights = std::move(weights);
      a.scale.shape = ::ml_drift::OHWI(n, 1, 1, blocks);
      fc->operation.attributes = std::move(a);
      return y;
    };
    auto shared_projections = [&] {
      shared_hidden = NewValue(f.k);
      auto* both = dense(hidden, 2 * f.k, 0);
      Add(kSwigluType, {both}, {shared_hidden})->operation.attributes =
          GluAttributes{};
      shared_down = dense(shared_hidden, f.h, 1);
    };
    if (!external_routes) shared_projections();
    // The shared projections can precede the producers of the route inputs.
    if (connected) {
      logits = NewValue(experts);
      auto* probabilities = NewValue(experts);
      auto* selected = NewValue(routes);
      auto* total = NewValue(1);
      Value* capped = logits;
      if (cap_softmax) {
        for (const auto& [op, bound] : {std::pair{Op::kMaximum, -65504.f},
                                        std::pair{Op::kMinimum, 65504.f}}) {
          auto* result = NewValue(experts);
          Add(ToString(op), {capped}, {result})->operation.attributes =
              ::ml_drift::ElementwiseAttributes{bound};
          capped = result;
        }
      }
      Add(ToString(Op::kSoftmax), {capped}, {probabilities})
          ->operation.attributes =
          ::ml_drift::SoftmaxAttributes{::ml_drift::Axis::kChannels};
      Add(ToString(Op::kTopK), {probabilities}, {selected, ids})
          ->operation.attributes = ::ml_drift::TopKAttributes{routes};
      Add(ToString(Op::kReduceSum), {selected}, {total})->operation.attributes =
          ::ml_drift::ReduceAttributes{{::ml_drift::Axis::kChannels}};
      Add(ToString(Op::kDiv), {selected, total}, {weights});
    }
    moe = Add(kMoeExpertsType, {hidden, weights, ids}, {});
    MoeExpertsAttributes a;
    a.num_experts = experts;
    a.num_active_experts = routes;
    a.model_dim = f.h;
    a.hidden_dim = f.k;

    a.weight_type = MoeExpertsAttributes::WeightType::kInt4;
    a.activation = f.h == 2816 || (f.h == 192 && f.raw) || f.h == 32
                       ? MoeExpertsAttributes::Activation::kGeluTanh
                       : MoeExpertsAttributes::Activation::kSilu;
    auto projection = [&](int out, int in, MoeScaleTensor& scale) {
      auto* packed =
          NewValue(experts * out * in / 2, f.raw ? Type::kInt4 : Type::kUint8);
      constants.insert(packed->id);
      graph.AddConsumer(moe->id, packed->id);
      scale.shape = ::ml_drift::OHWI(out, experts, 1, in / f.block);
      auto* scales = NewValue(4 * in / f.block);
      scales->tensor.shape = BHWC(1, experts, out / 4, 4 * in / f.block);
      scale.id = 4;
      constants.insert(scales->id);
      graph.AddConsumer(moe->id, scales->id);
    };
    projection(f.k, f.h, a.ff_gate_scale.emplace());
    projection(f.k, f.h, a.ff1_scale.emplace());
    projection(f.h, f.k, a.linear_scale.emplace());
    auto* multiplier = NewValue(experts);
    constants.insert(multiplier->id);
    graph.AddConsumer(moe->id, multiplier->id);
    output = NewValue(f.h);
    graph.SetProducer(moe->id, output->id);
    moe->operation.attributes = std::move(a);
    if (f.per_row) SetRoutedScaleGroups(1, 1, 1);

    if (external_routes) shared_projections();
    row = NewValue(f.h);
    constants.insert(row->id);
    auto* product = NewValue(f.h);
    Add(ToString(Op::kMul), {hidden, row}, {product});
    dot = NewValue(1);
    Add(ToString(Op::kReduceSum), {product}, {dot})->operation.attributes =
        ::ml_drift::ReduceAttributes{{::ml_drift::Axis::kChannels}};
    auto* factor = NewValue(1);
    Add(ToString(Op::kSigmoid), {dot}, {factor});
    weighted = NewValue(f.h);
    if (f.int8_shared)
      Add(ToString(Op::kMul), {factor, shared_down}, {weighted});
    else
      Add(ToString(Op::kMul), {shared_down, factor}, {weighted});
    joined = NewValue(f.h);
    if (f.int8_shared)
      Add(ToString(Op::kAdd), {output, weighted}, {joined});
    else
      Add(ToString(Op::kAdd), {weighted, output}, {joined});
  }
  void SetRoutedScaleGroups(int gate_groups, int up_groups, int down_groups) {
    auto& attr =
        std::any_cast<MoeExpertsAttributes&>(moe->operation.attributes);
    auto inputs = graph.FindInputs(moe->id);
    auto set = [&](MoeScaleTensor& scale, int index, int groups) {
      scale.shape.i = groups;
      inputs[index]->tensor.shape.c = 4 * groups;
    };
    set(*attr.ff_gate_scale, 4, gate_groups);
    set(*attr.ff1_scale, 6, up_groups);
    set(*attr.linear_scale, 8, down_groups);
  }

  void MoveRoutedBeforeAdd() {
    auto* add = graph.FindProducer(joined->id);
    for (Node* node : {moe, add}) {
      const bool routed = node == moe;
      auto inputs = graph.FindInputs(node->id);
      auto outputs = graph.FindOutputs(node->id);
      auto op = std::move(node->operation);
      ABSL_ASSERT_OK(graph.DeleteNode(node->id));
      auto* moved = graph.NewNode();
      moved->operation = std::move(op);
      for (auto* v : inputs) graph.AddConsumer(moved->id, v->id);
      for (auto* v : outputs) graph.SetProducer(moved->id, v->id);
      if (routed) moe = moved;
    }
  }

  // Give the packed fixture real upstream producers. The raw fixture retains
  // the shared-manager graph inputs and their required linear descriptors.
  void PreparePrivateWeights() {
    if (!prepare_private_weights) return;
    prepare_private_weights = false;
    for (auto* n : graph.nodes()) {
      const auto inputs = graph.FindInputs(n->id);
      if (inputs.size() < 3 || !linear_scales.count(inputs[2]->id)) continue;
      // A linear scale descriptor is supplied via predefined I/O in the
      // external FC form. Use the parser's inline FC form for private weights.
      std::mt19937 rng(1024 + inputs[1]->tensor.ref);
      if (auto* a = std::any_cast<::ml_drift::FullyConnectedInt8Attributes>(
              &n->operation.attributes)) {
        a->weights.data.resize(a->weights.shape.DimensionsProduct());
        for (auto& w : a->weights.data) w = static_cast<int>(rng() % 128) - 64;
      } else if (auto* a =
                     std::any_cast<::ml_drift::FullyConnectedInt4Attributes>(
                         &n->operation.attributes)) {
        ::ml_drift::Tensor<::ml_drift::OHWI, Type::kInt8> weights;
        weights.shape =
            std::get<::ml_drift::Tensor<::ml_drift::OHWI, Type::kInt4>>(
                a->weights)
                .shape;
        weights.data.resize(weights.shape.DimensionsProduct());
        for (auto& w : weights.data) w = static_cast<int>(rng() % 16) - 8;
        a->weights = std::move(weights);
        a->scale.data.assign(a->scale.shape.DimensionsProduct(), 0x1p-8f);
      } else {
        continue;
      }
      for (size_t i = 1; i < inputs.size(); ++i) {
        linear_scales.erase(inputs[i]->id);
        for (auto& scale : scale_inputs)
          if (scale == inputs[i]) scale = nullptr;
        for (auto& zp : zero_point_inputs)
          if (zp == inputs[i]) zp = nullptr;
        constants.erase(inputs[i]->id);
        ABSL_ASSERT_OK(graph.DeleteValue(inputs[i]->id));
      }
    }
    auto* hidden_producer = graph.FindProducer(hidden->id);
    Node* tail = hidden_producer;
    for (auto* v : graph.inputs()) {
      if (!constants.erase(v->id)) continue;
      auto* source = NewValue(v->tensor.shape.c, v->tensor.type);
      source->tensor.shape = v->tensor.shape;
      Node* copy;
      ABSL_ASSERT_OK(graph.InsertNodeAfter(tail->id, &copy));
      copy->operation.type = ToString(Op::kCopy);
      graph.AddConsumer(copy->id, source->id);
      graph.SetProducer(copy->id, v->id);
      stored_inputs.emplace(source->id, v->id);
      tail = copy;
    }
    // Keep the activation later than the gate row for ADD/MUL input ordering.
    if (tail != hidden_producer) {
      auto* input = graph.FindInputs(hidden_producer->id).front();
      ABSL_ASSERT_OK(graph.DeleteNode(hidden_producer->id));
      Node* activation;
      ABSL_ASSERT_OK(graph.InsertNodeAfter(tail->id, &activation));
      activation->operation.type = ToString(Op::kAbs);
      graph.AddConsumer(activation->id, input->id);
      graph.SetProducer(activation->id, hidden->id);
    }
  }

  void BindWeightDescriptors(::ml_drift::CreateGpuModelInfo& info,
                             bool bind_constants,
                             std::vector<ManagerTensor>& manager) {
    for (auto* v : graph.inputs()) {
      if (v->tensor.type == Type::kInt4 || linear_scales.count(v->id))
        info.predefined[v->id] = ::ml_drift::TensorDescriptor(
            v->tensor.type == Type::kInt4
                ? Type::kInt4
                : ::ml_drift::DeduceDataTypeFromPrecision(info.precision),
            info.storage_type, ::ml_drift::Layout::kLinear);
    }
    if (bind_constants) {
      manager.reserve(constants.size());
      for (auto* v : graph.inputs()) {
        if (!constants.count(v->id)) continue;
        const auto type =
            v->tensor.type == Type::kFloat32
                ? ::ml_drift::DeduceDataTypeFromPrecision(info.precision)
                : v->tensor.type;
        ::ml_drift::TensorDescriptor desc(type, info.storage_type,
                                          ::ml_drift::Layout::kHWC);
        if (auto it = info.predefined.find(v->id);
            it != info.predefined.end()) {
          desc = it->second;
          info.predefined.erase(it);
        }
        desc.SetBHWCShape(v->tensor.shape);
        manager.emplace_back(std::move(desc));
        info.external_immutable_tensors[v->id] = &manager.back();
      }
    }
  }

  void LowerShared(const ::ml_drift::GpuInfo& gpu,
                   CalculationsPrecision precision, bool reference,
                   GpuModel* model, bool external_join = false,
                   bool bind_constants = false) {
    ASSERT_NO_FATAL_FAILURE(PreparePrivateWeights());
    ::ml_drift::CreateGpuModelInfo info;
    info.storage_type = ::ml_drift::TensorStorageType::kBuffer;
    info.precision = precision;
    std::vector<ManagerTensor> manager;
    BindWeightDescriptors(info, bind_constants, manager);
    Value* edge = joined;
    const auto consumers = graph.FindConsumers(joined->id);
    if (consumers.size() == 1) edge = graph.FindOutputs(consumers[0]->id)[0];
    Value* sink = nullptr;
    Node* reader = nullptr;
    if (!external_join && graph.FindConsumers(edge->id).empty()) {
      sink = NewValue(edge->tensor.shape.c);
      reader = Add(ToString(Op::kSoftmax), {edge}, {sink});
      reader->operation.attributes =
          ::ml_drift::SoftmaxAttributes{::ml_drift::Axis::kChannels};
    }
    LiteRtOpSelector stock(&info, &gpu);
    // Without shared-weight ownership information only routed decode can match.
    MetalMoeOpSelector selector(&info, &gpu, &context,
                                reference ? nullptr : &constants, &fc_weights);
    ::ml_drift::OpSelector* lowering = &stock;
    if (options.enable_moe_decode_fusion && IsDecodeMetalDevice(gpu, 1))
      lowering = &selector;
    ABSL_ASSERT_OK(
        ::ml_drift::GraphToGpuModel(graph, info, gpu, model, lowering));
    // Feed the layer's stored inputs for the arithmetic comparison. Selection
    // saw their actual producers and the complete partition I/O above.
    for (const auto& [input, stored] : stored_inputs) {
      if (!graph.GetValue(stored) || !graph.FindProducer(stored)) continue;
      const auto producer = std::find_if(
          model->nodes.begin(), model->nodes.end(), [&](const auto& n) {
            return n.outputs == std::vector<::ml_drift::ValueId>{stored};
          });
      ASSERT_NE(producer, model->nodes.end());
      ASSERT_EQ(producer->inputs, std::vector<::ml_drift::ValueId>{input});
      model->nodes.erase(producer);
      model->tensors.erase(input);
      for (auto& entry : model->input_ids_and_refs) {
        if (entry.first == input) entry.first = stored;
      }
    }
    if (reader) {
      // Observe the layer's stored edge after normal graph selection.
      ASSERT_EQ(model->nodes.back().outputs.front(), sink->id);
      model->nodes.pop_back();
      for (auto& output : model->output_ids_and_refs) {
        if (output.first == sink->id) output.first = edge->id;
      }
      model->tensors.erase(sink->id);
      ABSL_ASSERT_OK(graph.DeleteNode(reader->id));
      ABSL_ASSERT_OK(graph.DeleteValue(sink->id));
    }
  }
};

using SharedEdges = std::array<std::vector<uint8_t>, 6>;

void PrepareSharedInputs(SharedGraph& r, GpuModel& model, uint32_t seed,
                         int routes, int experts, bool isolate_shared,
                         const std::set<::ml_drift::ValueId>& mutable_ids,
                         std::vector<TensorFloat32>& inputs,
                         const std::vector<float>* router_logits = nullptr) {
  model.input_ids_and_refs.clear();
  for (auto* v : r.graph.inputs()) {
    v = r.StoredInput(v);
    auto& d = model.tensors.at(v->id);
    std::mt19937 rng(seed + 31u * v->id);
    if (v->tensor.type == SharedGraph::Type::kUint8 ||
        v->tensor.type == SharedGraph::Type::kInt4) {
      std::vector<uint8_t> bytes(d.GetMemorySizeInBytes());
      for (size_t i = 0; i < bytes.size(); i += 4) {
        uint32_t word = rng();
        std::memcpy(bytes.data() + i, &word,
                    std::min(size_t{4}, bytes.size() - i));
      }
      d.SetData(std::move(bytes));
    } else if (v->tensor.type == SharedGraph::Type::kInt32) {
      ::ml_drift::TensorInt32 ids;
      ids.shape = d.GetBHWCShape();
      ids.data.resize(routes);
      for (int i = 0; i < routes; ++i)
        ids.data[i] = i < 2 ? experts - 1 : rng() % experts;
      d.UploadData(ids);
    } else {
      TensorFloat32 t;
      t.shape = d.GetBHWCShape();
      t.data.resize(t.shape.DimensionsProduct());
      for (float& x : t.data)
        x = (v == r.row || v == r.hidden || v == r.logits)
                ? (static_cast<int>(rng() % 1023) - 511) * 0x1p-11f
                : (16 + rng() % 31) * 0x1p-12f;
      for (int ref = 0; ref < 2; ++ref) {
        if (v == r.scale_inputs[ref]) {
          const auto& sc = *r.scales[ref];
          t.data.assign(sc.data, sc.data + sc.size);
        }
        if (v == r.zero_point_inputs[ref])
          std::fill(t.data.begin(), t.data.end(), 0.f);
      }
      if (isolate_shared && v == r.graph.FindInputs(r.moe->id).back())
        std::fill(t.data.begin(), t.data.end(), 0.f);
      if (v == r.logits && router_logits) {
        ASSERT_EQ(router_logits->size(), t.data.size());
        t.data = *router_logits;
      }
      if (v == r.hidden || v == r.logits || mutable_ids.count(v->id)) {
        model.input_ids_and_refs.emplace_back(v->id, inputs.size());
        inputs.push_back(std::move(t));
        continue;
      }
      d.UploadData(t);
    }
    model.const_tensors[v->id] = std::move(d);
    model.tensors.erase(v->id);
  }
}

void ExecuteShared(SharedGraph& r, GpuModel& model, uint32_t seed, int routes,
                   int experts, bool isolate_shared,
                   ::ml_drift::TestExecutionEnvironment* env,
                   SharedEdges* result,
                   std::vector<uint8_t>* dot_bytes = nullptr,
                   const SharedGraph::Value* tail = nullptr,
                   const std::vector<float>* router_logits = nullptr) {
  std::vector<TensorFloat32> inputs;
  ASSERT_NO_FATAL_FAILURE(PrepareSharedInputs(r, model, seed, routes, experts,
                                              isolate_shared, {}, inputs,
                                              router_logits));
  if (tail) {
    model.output_ids_and_refs = {{tail->id, 0}};
    TensorFloat32 output;
    ABSL_ASSERT_OK(env->ExecuteGpuModel(
        inputs, std::vector<TensorFloat32*>{&output}, &model));
    ASSERT_EQ(output.shape, tail->tensor.shape);
    ASSERT_EQ(output.data.size(), tail->tensor.shape.DimensionsProduct());
    result->front().resize(output.data.size() * sizeof(float));
    std::memcpy(result->front().data(), output.data.data(),
                result->front().size());
    return;
  }
  int routed_fcs = 0;
  std::optional<::ml_drift::ValueId> routed_hidden;
  for (const auto& node : model.nodes) {
    if (node.name.find("moe_decode_down_combine") == 0 ||
        (node.name.find("fc1x1_uint4_batch_ids") != std::string::npos &&
         ++routed_fcs == 3)) {
      routed_hidden = node.inputs.front();
      break;
    }
  }
  ASSERT_TRUE(routed_hidden.has_value());
  const auto& last = model.nodes.back();
  auto hidden_id = last.name == "moe_decode_down_combine" ? last.inputs[8]
                                                          : r.shared_hidden->id;
  model.output_ids_and_refs = {{hidden_id, 0}, {r.joined->id, 1}};
  TensorFloat32 hidden, joined;
  ABSL_ASSERT_OK(env->ExecuteGpuModel(
      inputs, std::vector<TensorFloat32*>{&hidden, &joined}, &model));
  const bool folded = last.name == "moe_decode_down_combine";
  const std::array<::ml_drift::ValueId, 3> extra = {
      folded ? last.inputs[9] : r.dot->id, r.shared_down->id, r.weighted->id};
  for (int i = 0; i < extra.size(); ++i) {
    if (folded && i > 0)
      continue;  // Both values live inside the down dispatch.
    const auto id = extra[i];
    const bool stored = std::any_of(
        model.nodes.begin(), model.nodes.end(), [id](const auto& n) {
          return std::find(n.outputs.begin(), n.outputs.end(), id) !=
                 n.outputs.end();
        });
    if (!stored) continue;
    auto bytes = model.tensors.at(id).GetData();
    ASSERT_FALSE(bytes.empty());
    (*result)[2 + i].assign(bytes.begin(), bytes.end());
  }
  const auto routed_bytes = model.tensors.at(*routed_hidden).GetData();
  ASSERT_FALSE(routed_bytes.empty());
  result->back().assign(routed_bytes.begin(), routed_bytes.end());
  if (dot_bytes) {
    ASSERT_FALSE((*result)[2].empty());
    *dot_bytes = (*result)[2];
  }
  for (int i = 0; i < 2; ++i) {
    auto bytes = model.tensors.at(i == 0 ? hidden_id : r.joined->id).GetData();
    ASSERT_FALSE(bytes.empty());
    const auto& values = i == 0 ? hidden.data : joined.data;
    ASSERT_TRUE(std::all_of(values.begin(), values.end(),
                            [](float x) { return std::isfinite(x); }));
    ASSERT_TRUE(std::any_of(values.begin(), values.end(),
                            [](float x) { return x != 0.f; }));
    (*result)[i].assign(bytes.begin(), bytes.end());
  }
}

void CompareStoredEdges(const SharedEdges& actual, const SharedEdges& reference,
                        uint32_t seed) {
  constexpr const char* names[] = {"shared hidden",    "final",
                                   "stored dot",       "shared down",
                                   "weighted product", "routed hidden"};
  for (int i = 0; i < actual.size(); ++i) {
    if (i >= 2 && i <= 4 && (actual[i].empty() || reference[i].empty()))
      continue;
    EXPECT_EQ(actual[i], reference[i]) << names[i] << ", seed " << seed;
  }
}

void CheckSharedGraph(bool connected) {
#ifdef MOE_EXECUTE_METAL
  ::ml_drift::metal::MetalExecutionEnvironment env;
  auto* execution = &env;
  const auto& gpu = env.GetGpuInfo();
#else
  ::ml_drift::TestExecutionEnvironment* execution = nullptr;
  const auto gpu = ModeledM4();
#endif
  for (Fixture f : {Fixture{2048, 512, 32, false},
                    {2048, 512, 64, false},
                    {2048, 512, 128, false},
                    {2048, 512, 128, true, true},
                    {2048, 512, 128, true, true, true},
                    {2048, 512, 128, false, true, true},
                    {2816, 704, 32, false},
                    {192, 96, 32, true},
                    {192, 96, 32, false},
                    {1024, 32, 32, false},
                    {32, 1024, 32, false},
                    {60, 36, 12, true}}) {
    if (connected && f.h != 2048) continue;
    int experts = f.h == 2048 ? 256 : f.h == 2816 ? 128 : 9;
    int routes = experts >= 128 ? 8 : f.h == 1024 || f.h == 32 ? 1 : 3;
    for (auto prec : ::ml_drift::GetCalculationsPrecisions()) {
      SCOPED_TRACE(::testing::Message()
                   << f.h << "/" << f.k << "/" << f.block
                   << (f.int8_shared ? " INT8 " : " INT4 ") << ToString(prec));
      for (uint32_t seed : {8017u, 8727u, 12317u}) {
        SharedEdges expected;
        for (bool reference : {true, false}) {
          SharedGraph r(f, experts, routes, connected);
          GpuModel model;
          r.options.enable_moe_decode_fusion = !reference;
          ASSERT_NO_FATAL_FAILURE(r.LowerShared(gpu, prec, false, &model));
          if (!reference) {
            ASSERT_GE(model.nodes.size(), 2u);
            const auto& gate = model.nodes[model.nodes.size() - 2];
            const auto& down = model.nodes.back();
            ASSERT_EQ(gate.name, "moe_decode_gate_up");
            ASSERT_EQ(down.name, "moe_decode_down_combine");
            if (connected) {
              // Every preceding dispatch must feed one of the two route inputs.
              std::set<::ml_drift::ValueId> route_edges = {gate.inputs[1],
                                                           down.inputs[4]};
              for (int i = static_cast<int>(model.nodes.size()) - 3; i >= 0;
                   --i) {
                const auto& node = model.nodes[i];
                ASSERT_TRUE(std::any_of(
                    node.outputs.begin(), node.outputs.end(),
                    [&](auto id) { return route_edges.count(id); }));
                route_edges.insert(node.inputs.begin(), node.inputs.end());
              }
              EXPECT_TRUE(route_edges.count(r.logits->id));
            } else {
              ASSERT_EQ(model.nodes.size(), 2u);
            }
            EXPECT_EQ(down.outputs[0], r.joined->id);
            EXPECT_EQ(down.inputs[8], gate.outputs[gate.outputs.size() - 2]);
            EXPECT_EQ(down.inputs[9], gate.outputs.back());
          } else {
            EXPECT_GT(model.nodes.size(), 4);
          }
          if (!execution) continue;
          SharedEdges actual;
          ASSERT_NO_FATAL_FAILURE(ExecuteShared(r, model, seed, routes, experts,
                                                seed == 12317u, execution,
                                                &actual));
          if (reference)
            expected = std::move(actual);
          else
            CompareStoredEdges(actual, expected, seed);
        }
        if (!execution) break;
      }
    }
  }
}

TEST(MoeDecodeBitwiseTest, SharedExpertFeedsFinalAdd) {
  CheckSharedGraph(false);
}

TEST(MoeDecodeBitwiseTest, SharedExpertWithUpstreamRouting) {
  CheckSharedGraph(true);
}

TEST(MoeDecodeBitwiseTest, WholeLayerMatchesStock) {
#ifdef MOE_EXECUTE_METAL
  ::ml_drift::metal::MetalExecutionEnvironment env;
  const auto& gpu = env.GetGpuInfo();
#else
  const auto gpu = ModeledM4();
#endif
  for (Fixture f : {Fixture{2048, 512, 128, true, true},
                    {2048, 512, 128, true, true, true},
                    {2048, 512, 128, false, true},
                    {2048, 512, 128, false, true, true},
                    {192, 96, 32, false},
                    {192, 96, 32, true},
                    {192, 96, 32, false, true},
                    {192, 96, 32, true, true},
                    {60, 36, 12, true}}) {
    const bool full_size = f.h == 2048;
    const int experts = full_size ? 256 : 9;
    const int routes = full_size ? 8 : 3;
    for (auto precision : ::ml_drift::GetCalculationsPrecisions()) {
      SharedEdges expected;
      for (int mode : {-1, 0, 1}) {
        SCOPED_TRACE(::testing::Message()
                     << f.h << "/" << f.k << " raw " << f.raw << " per row "
                     << f.per_row << " " << ToString(precision) << " mode "
                     << mode);
        SharedGraph r(f, experts, routes, full_size, false, full_size);
        r.options.enable_moe_decode_fusion = mode != -1;
        GpuModel model;
        ASSERT_NO_FATAL_FAILURE(
            r.LowerShared(gpu, precision, mode == 0, &model));
        const auto gate = std::find_if(
            model.nodes.begin(), model.nodes.end(),
            [](const auto& n) { return n.name == "moe_decode_gate_up"; });
        EXPECT_EQ(gate != model.nodes.end(), mode >= 0);
        if (gate != model.nodes.end()) {
          const bool router = full_size && precision != CalculationsPrecision::kF32;
          EXPECT_EQ(gate->outputs.size(), mode == 1 ? (router ? 5u : 3u) : 1u);
        }
#ifdef MOE_EXECUTE_METAL
        SharedEdges actual;
        ASSERT_NO_FATAL_FAILURE(ExecuteShared(r, model, 8727, routes, experts,
                                              false, &env, &actual));
        if (mode == -1)
          expected = std::move(actual);
        else
          CompareStoredEdges(actual, expected, 8727);
#endif
      }
    }
  }
}

// Keep identical graph IDs, weights and FP16 logits in both runs. The
// control's upper bound rounds to the same half but misses the router match.
TEST(MoeDecodeBitwiseTest, CappedRouterPreservesIdsScoresAndExpertBytes) {
#ifdef MOE_EXECUTE_METAL
  ::ml_drift::metal::MetalExecutionEnvironment env;
  const auto& gpu = env.GetGpuInfo();
#else
  const auto gpu = ModeledM4();
#endif
  for (bool router_first : {false, true}) {
    for (int pattern = 0; pattern < 4; ++pattern) {
      SCOPED_TRACE(::testing::Message() << router_first << "/" << pattern);
      std::vector<float> logits(256, 0.f);
      if (pattern == 1) {
        // Distinct FP16 logits can still produce identical FP16 probabilities.
        logits[255] = 0x1p-20f;
      } else if (pattern == 2) {
        std::fill(logits.begin(), logits.end(), -65504.f);
        logits[255] = 65504.f;
      } else if (pattern == 3) {
        std::mt19937 rng(8727);
        for (auto& v : logits)
          v = (static_cast<int>(rng() % 4096) - 2048) * 0x1p-9f;
      }
#ifdef MOE_EXECUTE_METAL
      SharedEdges expected;
      std::vector<uint8_t> expected_ids, expected_scores;
#endif
      for (bool fused : {false, true}) {
        SharedGraph r({256, 96, 32, true, true}, 256, 8, true, router_first,
                      true);
        if (!fused) {
          auto* lower = r.graph.FindConsumers(r.logits->id).front();
          auto* upper =
              r.graph.FindConsumers(r.graph.FindOutputs(lower->id)[0]->id)
                  .front();
          upper->operation.attributes =
              ::ml_drift::ElementwiseAttributes{65503.f};
        }
        GpuModel model;
        ASSERT_NO_FATAL_FAILURE(
            r.LowerShared(gpu, CalculationsPrecision::kF16, false, &model));
        ASSERT_GE(model.nodes.size(), 2u);
        const auto& gate = model.nodes[model.nodes.size() - 2];
        const auto& down = model.nodes.back();
        ASSERT_EQ(gate.name, "moe_decode_gate_up");
        ASSERT_EQ(down.name, "moe_decode_down_combine");
        ASSERT_EQ(gate.outputs.size(), fused ? 5u : 3u);
        if (fused) {
          // The fixture supplies logits, so only the linked clamps precede the
          // pair.
          ASSERT_EQ(model.nodes.size(), 3u);
          EXPECT_EQ(gate.inputs[1], model.nodes.front().outputs.front());
          EXPECT_EQ(gate.outputs[3], down.inputs[1]);
          EXPECT_EQ(gate.outputs[4], down.inputs[4]);
        }
#ifdef MOE_EXECUTE_METAL
        SharedEdges actual;
        ASSERT_NO_FATAL_FAILURE(ExecuteShared(r, model, 8727, 8, 256, false,
                                              &env, &actual, nullptr, nullptr,
                                              &logits));
        const auto ids = model.tensors.at(down.inputs[1]).GetData();
        const auto scores = model.tensors.at(down.inputs[4]).GetData();
        ASSERT_EQ(ids.size(), 8u * sizeof(int32_t));
        ASSERT_EQ(scores.size(), 8u * sizeof(uint16_t));
        if (pattern == 0 || pattern == 1) {
          for (int i = 0; i < 8; ++i) {
            int32_t id;
            std::memcpy(&id, ids.data() + i * sizeof(id), sizeof(id));
            EXPECT_EQ(id, i);
          }
        }
        if (!fused) {
          expected = std::move(actual);
          expected_ids.assign(ids.begin(), ids.end());
          expected_scores.assign(scores.begin(), scores.end());
        } else {
          CompareStoredEdges(actual, expected, 8727);
          EXPECT_TRUE(std::equal(ids.begin(), ids.end(), expected_ids.begin()));
          EXPECT_TRUE(std::equal(scores.begin(), scores.end(),
                                 expected_scores.begin()));
        }
#endif
      }
    }
  }
}

// The fold must pick the experts the stock router picks on the device, where
// Metal compiles with fast math. Both programs run over seeded rows: random
// logits with four boundary rows, and rows whose eighth and ninth largest
// logits are 2^-12 apart, so FP16 rounding can tie the last pick. Each program
// is compiled once and every row rewrites only the logits; the ID and FP16
// weight bytes of every row must match.
TEST(MoeDecodeBitwiseTest, CappedRouterMatchesStockNearTheCutoff) {
#ifdef MOE_EXECUTE_METAL
  ::ml_drift::metal::MetalDevice device;
  const auto& gpu = device.GetInfo();
  constexpr int kRandomRows = 2048;
  constexpr int kCutoffRows = 4096;
  // Rows below 1004 are seeded with 0x4d4f4500 + row, later rows by profile.
  const auto row_logits = [](int row, bool cutoff) {
    const auto mix = [](uint32_t n) {
      n ^= n >> 16;
      n *= 0x7feb352du;
      n ^= n >> 15;
      n *= 0x846ca68bu;
      return n ^ (n >> 16);
    };
    const uint32_t seeds[] = {8017u, 8727u, 12317u};
    const int profile = row - 1004;
    std::mt19937 rng(row < 1004
                         ? 0x4d4f4500u + row
                         : mix(seeds[profile % 3] +
                               65537u * static_cast<uint32_t>(profile / 3)));
    std::vector<float> logits(256);
    for (int i = 0; i < 256; ++i) {
      const uint32_t draw = rng();
      float x = (static_cast<int>(draw % 8193) - 4096) * 0x1p-9f;
      if (cutoff) {
        x = -(100 + static_cast<int>(draw % 8000)) * 0x1p-10f;
        if (i < 7) x = 0.5f + static_cast<float>(i) * 0.25f;
        if (i == 7) x = 0.f;
        if (i == 8) x = 0x1p-12f;
      } else if (row == 0) {
        x = 0.f;
      } else if (row == 1) {
        x = i == 255 ? 0x1p-20f : 0.f;
      } else if (row == 2) {
        x = i == 255 ? 65504.f : -65504.f;
      } else if (row == 3) {
        x = (i % 2) ? 65504.f : -65504.f;
      }
      logits[i] = x;
    }
    return logits;
  };
  id<MTLCommandQueue> queue = [device.device() newCommandQueue];
  std::array<std::vector<std::vector<uint8_t>>, 2> picks;
  int tied = 0;
#else
  const auto gpu = ModeledM4();
#endif
  for (bool fused : {false, true}) {
    SCOPED_TRACE(fused ? "fused" : "stock");
    SharedGraph r({256, 96, 32, true, true}, 256, 8, true, false, true);
    if (!fused) {
      auto* lower = r.graph.FindConsumers(r.logits->id).front();
      auto* upper =
          r.graph.FindConsumers(r.graph.FindOutputs(lower->id)[0]->id).front();
      upper->operation.attributes = ::ml_drift::ElementwiseAttributes{65503.f};
    }
    GpuModel model;
    ASSERT_NO_FATAL_FAILURE(
        r.LowerShared(gpu, CalculationsPrecision::kF16, false, &model));
    ASSERT_GE(model.nodes.size(), 2u);
    const auto& gate = model.nodes[model.nodes.size() - 2];
    const auto& down = model.nodes.back();
    ASSERT_EQ(gate.name, "moe_decode_gate_up");
    ASSERT_EQ(down.name, "moe_decode_down_combine");
    ASSERT_EQ(gate.outputs.size(), fused ? 5u : 3u);
    const ::ml_drift::ValueId ids = down.inputs[1];
    const ::ml_drift::ValueId weights = down.inputs[4];
    if (fused) {
      ASSERT_EQ(gate.outputs[3], ids);
      ASSERT_EQ(gate.outputs[4], weights);
    }
#ifdef MOE_EXECUTE_METAL
    std::vector<TensorFloat32> inputs;
    ASSERT_NO_FATAL_FAILURE(
        PrepareSharedInputs(r, model, 8727, 8, 256, false, {}, inputs));
    const auto feeds = model.input_ids_and_refs;
    // Outputs keep both routing tensors readable after each run.
    for (const auto value : {ids, weights}) {
      model.output_ids_and_refs.emplace_back(
          value,
          static_cast<::ml_drift::ValueId>(model.output_ids_and_refs.size()));
    }
    ::ml_drift::CreateGpuModelInfo info;
    info.storage_type = ::ml_drift::TensorStorageType::kBuffer;
    info.precision = CalculationsPrecision::kF16;
    ::ml_drift::metal::InferenceContext context;
    ABSL_ASSERT_OK(context.InitFromGpuModel(info, &model, &device));
    std::optional<TensorFloat32> logits;
    for (const auto& [value, ref] : feeds) {
      if (value == r.logits->id) {
        logits = inputs[ref];
      } else {
        ABSL_ASSERT_OK(context.SetInputTensor(value, inputs[ref]));
      }
    }
    ASSERT_TRUE(logits.has_value());
    ASSERT_EQ(logits->data.size(), 256u);
    auto& rows = picks[fused ? 1 : 0];
    for (int n = 0; n < kRandomRows + kCutoffRows; ++n) {
      // The near-cutoff rows start at row 4, after the boundary rows.
      const bool cutoff = n >= kRandomRows;
      const int row = cutoff ? n - kRandomRows + 4 : n;
      @autoreleasepool {
        logits->data = row_logits(row, cutoff);
        ABSL_ASSERT_OK(context.SetInputTensor(r.logits->id, *logits));
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        context.EncodeWithCommandBuffer(commands);
        [commands commit];
        [commands waitUntilCompleted];
        ASSERT_TRUE(commands.status == MTLCommandBufferStatusCompleted) << row;
      }
      std::vector<uint8_t> bytes;
      for (const auto value : {ids, weights}) {
        auto* tensor = context.GetTensor(value);
        ASSERT_NE(tensor, nullptr);
        ::ml_drift::TensorDescriptor stored;
        ABSL_ASSERT_OK(tensor->ToDescriptor(&stored, device.device()));
        const auto& data = stored.GetData();
        bytes.insert(bytes.end(), data.begin(), data.end());
      }
      ASSERT_EQ(bytes.size(), 8 * sizeof(int32_t) + 8 * sizeof(uint16_t));
      if (cutoff) {
        // IDs 0 to 6 hold the seven largest logits; only the eighth is open.
        std::array<int32_t, 8> picked;
        std::memcpy(picked.data(), bytes.data(), sizeof(picked));
        std::sort(picked.begin(), picked.begin() + 7);
        for (int i = 0; i < 7; ++i) ASSERT_EQ(picked[i], i) << row;
        ASSERT_TRUE(picked[7] == 7 || picked[7] == 8) << row;
        if (!fused && picked[7] == 7) ++tied;
      }
      rows.push_back(std::move(bytes));
    }
#endif
  }
#ifdef MOE_EXECUTE_METAL
  // A tie keeps the lower ID, so stock rows that end with ID 7 were tied.
  EXPECT_GT(tied, 0);
  ASSERT_EQ(picks[0].size(), picks[1].size());
  int differing = 0;
  for (size_t n = 0; n < picks[0].size(); ++n) {
    if (picks[0][n] != picks[1][n] && differing++ == 0) {
      ADD_FAILURE() << "first differing row index " << n;
    }
  }
  EXPECT_EQ(differing, 0);
#endif
}

TEST(MoeDecodeTest, RouterIntermediateWithAnotherReaderKeepsItsProducer) {
  for (bool graph_output : {false, true}) {
    SharedGraph r({256, 96, 32, true, true}, 256, 8, true, true, true);
    const auto id = r.graph.FindInputs(r.moe->id)[2]->id;
    auto* top = r.graph.FindProducer(id);
    auto* values = r.graph.FindOutputs(top->id)[0];
    if (graph_output) {
      r.graph.AddKnownGraphOutput(values);
    } else {
      r.Add(ToString(SharedGraph::Op::kAbs), {values}, {r.NewValue(8)});
    }
    GpuModel model;
    ASSERT_NO_FATAL_FAILURE(
        r.LowerShared(ModeledM4(), CalculationsPrecision::kF16, false, &model));
    const auto gate = std::find_if(
        model.nodes.begin(), model.nodes.end(),
        [](const auto& n) { return n.name == "moe_decode_gate_up"; });
    ASSERT_NE(gate, model.nodes.end());
    EXPECT_EQ(gate->inputs[1], id);
    EXPECT_EQ(gate->outputs.size(), 3u);
  }
}

// A write between the original softmax and the shared-expert window may
// alias a bound input. The router must stay before that write.
TEST(MoeDecodeTest, RouterCannotCrossAnOutsideWrite) {
  SharedGraph r({256, 96, 32, true, true}, 256, 8, true, true, true);
  const auto args = r.graph.FindInputs(r.moe->id);
  auto* div = r.graph.FindProducer(args[1]->id);
  SharedGraph::Node* writer;
  ABSL_ASSERT_OK(r.graph.InsertNodeAfter(div->id, &writer));
  writer->operation.type = ToString(SharedGraph::Op::kCopy);
  r.graph.AddConsumer(writer->id, r.NewValue(256)->id);
  auto* exposed = r.NewValue(256);
  r.graph.SetProducer(writer->id, exposed->id);
  GpuModel model;
  ASSERT_NO_FATAL_FAILURE(
      r.LowerShared(ModeledM4(), CalculationsPrecision::kF16, false, &model));
  const auto gate = std::find_if(
      model.nodes.begin(), model.nodes.end(),
      [](const auto& n) { return n.name == "moe_decode_gate_up"; });
  ASSERT_NE(gate, model.nodes.end());
  ASSERT_EQ(gate->outputs.size(), 3u);
  EXPECT_EQ(gate->inputs[1], args[2]->id);
  const auto write = std::find_if(
      model.nodes.begin(), gate,
      [&](const auto& n) { return n.outputs.front() == exposed->id; });
  ASSERT_NE(write, gate);
  EXPECT_TRUE(std::any_of(model.nodes.begin(), write, [&](const auto& n) {
    return n.outputs.front() == args[1]->id;
  }));
}

// The ordinary reference links reduce -> sigmoid. Pin its dot in this
// second run. Down and weighted are threadgroup/private in the candidate.
// Route each to its existing destination in a separate diagnostic dispatch.
TEST(MoeDecodeBitwiseTest, SharedExpertStoredEdges) {
#ifdef MOE_EXECUTE_METAL
  ::ml_drift::metal::MetalExecutionEnvironment env;
  const auto& gpu = env.GetGpuInfo();
#else
  const auto gpu = ModeledM4();
#endif
  for (bool int8 : {false, true}) {
    for (auto precision : ::ml_drift::GetCalculationsPrecisions()) {
      for ([[maybe_unused]] uint32_t seed : {8017u, 8727u, 12317u}) {
        std::array<std::vector<uint8_t>, 2> reference_edges;
        std::vector<uint8_t> reference_dot;
        for (int pass : {0, 1, 2}) {
          SharedGraph r({192, 96, 32, false, int8}, 9, 3);
          // In this order the reference stores weighted before routed + ADD.
          ASSERT_NO_FATAL_FAILURE(r.MoveRoutedBeforeAdd());
          if (pass == 0) r.graph.AddKnownGraphOutput(r.dot);
          GpuModel model;
          ASSERT_NO_FATAL_FAILURE(
              r.LowerShared(gpu, precision, pass == 0, &model));
          if (pass == 0) {
            ASSERT_TRUE(model.tensors.count(r.dot->id));
            ASSERT_TRUE(model.tensors.count(r.shared_down->id));
            ASSERT_TRUE(model.tensors.count(r.weighted->id));
            ASSERT_EQ(model.nodes.back().name,
                      "moe_decode_down_combine -> add");
          } else {
            ASSERT_EQ(model.nodes.size(), 2u);
            auto& body = model.nodes.back().gpu_operation->code_;
            const std::string add = "res_value = routed + weighted;";
            const auto at = body.find(add);
            ASSERT_NE(at, std::string::npos);
            body.replace(at, add.size(),
                         pass == 1 ? "res_value = shared_down[col];"
                                   : "res_value = weighted;");
          }
#ifdef MOE_EXECUTE_METAL
          SharedEdges edges;
          std::vector<uint8_t> dot;
          ASSERT_NO_FATAL_FAILURE(
              ExecuteShared(r, model, seed, 3, 9, false, &env, &edges, &dot));
          if (pass == 0) {
            reference_dot = std::move(dot);
            int i = 0;
            for (auto* value : {r.shared_down, r.weighted}) {
              auto bytes = model.tensors.at(value->id).GetData();
              ASSERT_FALSE(bytes.empty());
              reference_edges[i++].assign(bytes.begin(), bytes.end());
            }
          } else {
            // The folded dot is stored as a vector; the reference as a scalar.
            ASSERT_GE(dot.size(), reference_dot.size());
            EXPECT_EQ(std::vector<uint8_t>(dot.begin(),
                                           dot.begin() + reference_dot.size()),
                      reference_dot)
                << "stored dot, seed " << seed;
            EXPECT_EQ(edges[1], reference_edges[pass - 1])
                << (pass == 1 ? "shared down" : "weighted product") << ", seed "
                << seed;
          }
#endif
        }
      }
    }
  }
}

TEST(MoeDecodeTest, SharedExpertPreparesInlineConstants) {
  SharedGraph intact({192, 96, 32, false}, 9, 3);
  ::ml_drift::GpuModel model;
  ASSERT_NO_FATAL_FAILURE(intact.LowerShared(
      ModeledM4(), ::ml_drift::CalculationsPrecision::kF16, false, &model));
  ASSERT_EQ(model.nodes.size(), 2u);
  ASSERT_EQ(model.nodes.back().name, "moe_decode_down_combine");
  for (auto precision : ::ml_drift::GetCalculationsPrecisions()) {
    std::vector<std::vector<uint8_t>> expected;
    for (bool reference : {true, false}) {
      SharedGraph r({192, 96, 32, false}, 9, 3);
      for (auto* n : r.graph.nodes()) {
        auto* a = std::any_cast<::ml_drift::FullyConnectedInt4Attributes>(
            &n->operation.attributes);
        if (!a) continue;
        const auto values = r.graph.FindInputs(n->id);
        ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt8>
            expanded;
        const auto weight_ref = values[1]->tensor.ref;
        expanded.shape = std::get<::ml_drift::Tensor<
            ::ml_drift::OHWI, ::ml_drift::DataType::kInt4>>(a->weights)
                             .shape;
        expanded.data.resize(expanded.shape.DimensionsProduct());
        std::mt19937 rng(2000 + weight_ref);
        for (auto& x : expanded.data) x = static_cast<int>(rng() % 16) - 8;
        a->weights = std::move(expanded);
        a->scale.data.resize(a->scale.shape.DimensionsProduct());
        for (auto& x : a->scale.data) x = (16 + rng() % 24) * 0x1p-11f;
        ABSL_ASSERT_OK(r.graph.DeleteValue(values[1]->id));
        ABSL_ASSERT_OK(r.graph.DeleteValue(values[2]->id));
      }
      // The unary MUL representation stores its constant gate row in attrs.
      auto dot = r.graph.FindConsumers(r.row->id)[0];
      ::ml_drift::Tensor<::ml_drift::Linear, ::ml_drift::DataType::kFloat32>
          row;
      row.shape = ::ml_drift::Linear(192);
      row.data.resize(192);
      for (int i = 0; i < 192; ++i) row.data[i] = (i - 96) * 0x1p-10f;
      ::ml_drift::ElementwiseAttributes mul;
      mul.runtime_tensor_is_second = true;
      mul.param = std::move(row);
      dot->operation.attributes = std::move(mul);
      ABSL_ASSERT_OK(r.graph.DeleteValue(r.row->id));
      ::ml_drift::GpuModel model;
      ASSERT_NO_FATAL_FAILURE(
          r.LowerShared(ModeledM4(), precision, reference, &model));
      if (!reference) {
        ASSERT_EQ(model.nodes.size(), 2u);
        const auto& code = model.nodes.front().gpu_operation->code_;
        const auto product = code.find(" product = ");
        ASSERT_NE(product, std::string::npos);
        const auto row = code.find("args.shared_row", product);
        const auto token = code.find("args.src_buffer", product);
        EXPECT_LT(row, token);
        EXPECT_NE(token, std::string::npos);
      }
      std::vector<std::vector<uint8_t>> actual;
      for (const auto& n : model.nodes) {
        const auto& names = n.gpu_operation->GetSrcTensorsNames();
        for (int i = 0; i < names.size(); ++i) {
          if (names[i] != "shared_w" && names[i] != "shared_scale" &&
              !(n.name == "fc1x1_int4_weights" &&
                (names[i] == "weights" || names[i] == "weights_scale")))
            continue;
          auto data = model.const_tensors.at(n.inputs[i]).GetData();
          ASSERT_FALSE(data.empty());
          actual.emplace_back(data.begin(), data.end());
        }
      }
      ASSERT_EQ(actual.size(), 4u);
      if (reference)
        expected = std::move(actual);
      else
        EXPECT_EQ(actual, expected);
    }
  }
}

TEST(MoeDecodeBitwiseTest, SharedExpertStoredWeightedProduct) {
#ifdef MOE_EXECUTE_METAL
  ::ml_drift::metal::MetalExecutionEnvironment env;
  const auto& gpu = env.GetGpuInfo();
#else
  const auto gpu = ModeledM4();
#endif
  for (auto precision : ::ml_drift::GetCalculationsPrecisions()) {
    SharedEdges expected;
    for (bool reference : {true, false}) {
      SharedGraph r({192, 96, 32, false}, 9, 3);
      ASSERT_NO_FATAL_FAILURE(r.MoveRoutedBeforeAdd());
      GpuModel model;
      ASSERT_NO_FATAL_FAILURE(r.LowerShared(gpu, precision, reference, &model));
      if (reference) {
        ASSERT_EQ(model.nodes.back().name, "moe_decode_down_combine -> add");
      } else {
        ASSERT_EQ(model.nodes.size(), 2u);
        ASSERT_NE(model.nodes.back().gpu_operation->code_.find(
                      "#pragma METAL fp contract(off)"),
                  std::string::npos);
      }
#ifdef MOE_EXECUTE_METAL
      SharedEdges actual;
      ASSERT_NO_FATAL_FAILURE(
          ExecuteShared(r, model, 8017, 3, 9, false, &env, &actual));
      if (reference)
        expected = std::move(actual);
      else
        CompareStoredEdges(actual, expected, 8017);
#endif
    }
  }
}

TEST(MoeDecodeBitwiseTest, SharedExpertDeclinesAddThenReduce) {
#ifdef MOE_EXECUTE_METAL
  ::ml_drift::metal::MetalExecutionEnvironment env;
  const auto& gpu = env.GetGpuInfo();
#else
  const auto gpu = ModeledM4();
#endif
  for (auto precision : {::ml_drift::CalculationsPrecision::kF16,
                         ::ml_drift::CalculationsPrecision::kF32F16}) {
    std::string reference_code;
    for (bool reference : {true, false}) {
      SharedGraph r({32, 32, 8, false}, 9, 3);
      auto* sum = r.NewValue(1);
      r.Add(::ml_drift::ToString(SharedGraph::Op::kReduceSum), {r.joined},
            {sum})
          ->operation.attributes =
          ::ml_drift::ReduceAttributes{{::ml_drift::Axis::kChannels}};
      // Select main's ordinary routed FCs for the reference.
      if (reference) {
        r.tensors[4].type = kTfLiteFloat32;
      }
      ::ml_drift::GpuModel model;
      ASSERT_NO_FATAL_FAILURE(r.LowerShared(gpu, precision, reference, &model));
      const auto& reduce = model.nodes.back();
      ASSERT_EQ(reduce.inputs, (std::vector<::ml_drift::ValueId>{
                                   r.weighted->id, r.output->id}));
      ASSERT_EQ(reduce.outputs, (std::vector<::ml_drift::ValueId>{sum->id}));
      if (reference) {
        reference_code = reduce.gpu_operation->code_;
      } else {
        EXPECT_EQ(reduce.gpu_operation->code_, reference_code);
      }
#ifdef MOE_EXECUTE_METAL
      // Feed the specified stored edges into the selected dot reduction,
      // sigmoid, multiply and two-input sum. The FCs have already been lowered.
      auto* dot_node = r.graph.FindProducer(r.dot->id);
      auto* product = r.graph.FindInputs(dot_node->id)[0];
      auto dot = std::find_if(
          model.nodes.begin(), model.nodes.end(),
          [&](const ::ml_drift::GpuNode& n) {
            return n.inputs == std::vector<::ml_drift::ValueId>{product->id};
          });
      ASSERT_NE(dot, model.nodes.end());
      model.nodes.erase(model.nodes.begin(), dot);
      model.input_ids_and_refs = {
          {product->id, 0}, {r.shared_down->id, 1}, {r.output->id, 2}};
      std::vector<::ml_drift::TensorFloat32> inputs(3);
      for (auto& input : inputs) {
        input.shape = ::ml_drift::BHWC(1, 1, 1, 32);
        input.data.resize(32, 0.0f);
      }
      inputs[1].data[0] = 0x1p-10f;
      inputs[2].data[0] = 1.0f;
      inputs[2].data[1] = -1.0f;
      ::ml_drift::TensorFloat32 result;
      ABSL_ASSERT_OK(env.ExecuteGpuModel(
          inputs, std::vector<::ml_drift::TensorFloat32*>{&result}, &model));
      auto bytes = model.tensors.at(sum->id).GetData();
      uint16_t bits;
      ASSERT_GE(bytes.size(), sizeof(bits));
      std::memcpy(&bits, bytes.data(), sizeof(bits));
      EXPECT_EQ(bits, 0x1000u);  // binary16 encoding of 2^-11.
#endif
    }
  }
}

TEST(MoeDecodeTest, DecodeRequiresEmittedPipelineGroup) {
  struct Case {
    Fixture fixture;
    int experts;
    int routes;
    bool per_row = false;
  };
  for (const Case& c :
       {Case{{2048, 512, 128, true, true}, 256, 8},
        Case{{2048, 512, 128, true, true}, 256, 8, true},
        Case{{2816, 704, 32, false}, 128, 8}, Case{{192, 96, 32, false}, 9, 3},
        Case{{1024, 32, 32, false}, 9, 1}, Case{{32, 1024, 32, false}, 9, 1},
        Case{{60, 36, 12, true}, 9, 3}}) {
    for (bool reference : {true, false}) {
      SharedGraph r(c.fixture, c.experts, c.routes);
      if (c.per_row) r.SetRoutedScaleGroups(1, 1, 1);
      GpuModel model;
      ASSERT_NO_FATAL_FAILURE(r.LowerShared(
          ModeledM4(), CalculationsPrecision::kF16, reference, &model));
      // Encode the pre-tuning group, as InferenceContext does on a cache miss.
      for (auto& [id, desc] : model.tensors)
        desc.SetAccess(::ml_drift::AccessType::kReadWrite);
      for (auto& [id, desc] : model.const_tensors)
        desc.SetAccess(::ml_drift::AccessType::kRead);
      flatbuffers::FlatBufferBuilder buffer;
      buffer.Finish(::ml_drift::Encode(model, &buffer));
      GpuModel restored;
      ABSL_ASSERT_OK(
          ::ml_drift::Decode(flatbuffers::GetRoot<::ml_drift::data::GpuModel>(
                                 buffer.GetBufferPointer()),
                             &restored));
      ASSERT_EQ(restored.nodes.size(), model.nodes.size());
      int checked = 0;
      for (size_t i = 0; i < model.nodes.size(); ++i) {
        const auto& node = model.nodes[i];
        if (node.name != "moe_decode_gate_up" &&
            node.name != "moe_decode_down_combine")
          continue;
        const auto& op = *node.gpu_operation;
        const auto group = op.work_group_size_;
        const int threads = group.x * group.y * group.z;
        // Compile has the operation. Restore has its serialized node name.
        EXPECT_EQ(op.GetDebugName(), node.name);
        const auto& saved = restored.nodes[i];
        ASSERT_EQ(saved.name, node.name);
        ASSERT_EQ(saved.gpu_operation->work_group_size_, group);
        for (int limit : {threads, threads - 1}) {
          std::vector<::ml_drift::GPUOperation::DispatchInfo> dispatches;
          auto status = WithMoeDecodeTuningStatus([&] {
            op.GetPossibleDispatches(::ml_drift::TuningType::kFast, ModeledM4(),
                                     {0, limit}, &dispatches);
            // This is how the pinned Metal ComputeTask reports an empty list.
            return dispatches.empty()
                       ? absl::NotFoundError("No dispatch parameters")
                       : absl::OkStatus();
          });
          if (limit == threads) {
            ABSL_EXPECT_OK(status);
            ASSERT_EQ(dispatches.size(), 1);
            EXPECT_EQ(dispatches[0].work_group_size, group);
          } else {
            EXPECT_TRUE(dispatches.empty());
            EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
            EXPECT_NE(status.message().find(node.name), std::string_view::npos);
          }
        }
        ++checked;
      }
      EXPECT_EQ(checked, 2);
    }
  }
}

TEST(MoeDecodeBitwiseTest, RouteWeightsOverlapJoinedOutput) {
#ifdef MOE_EXECUTE_METAL
  ::ml_drift::metal::MetalDevice device;
  const auto& gpu = device.GetInfo();
#else
  const auto gpu = ModeledM4();
#endif
  for (bool main : {true, false}) {
    SharedGraph r({512, 96, 32, false}, 9, 3, false, true);
    if (main) {
      r.tensors[4].type = kTfLiteFloat32;
    }
    ::ml_drift::GpuModel model;
    ASSERT_NO_FATAL_FAILURE(r.LowerShared(
        gpu, ::ml_drift::CalculationsPrecision::kF32, main, &model,
        /*external_join=*/true));
    // The routed branch reads the route weights before the shared MUL + ADD.
    auto combine = std::find_if(model.nodes.begin(), model.nodes.end(),
                                [&](const ::ml_drift::GpuNode& n) {
                                  return n.name == "moe_scale_with_batch_ids" &&
                                         n.outputs.front() == r.output->id;
                                });
    ASSERT_NE(combine, model.nodes.end());
    ASSERT_EQ(combine->inputs[2], r.graph.FindInputs(r.moe->id)[1]->id);
    ASSERT_EQ(model.nodes.back().outputs.front(), r.joined->id);
    ASSERT_NE(std::find(model.nodes.back().inputs.begin(),
                        model.nodes.back().inputs.end(), r.output->id),
              model.nodes.back().inputs.end());
#ifdef MOE_EXECUTE_METAL
    // Exercise the selected suffix with a prescribed projection, as in the
    // ADD/reduce witness. Both IDs below refer to byte zero of the same buffer.
    ::ml_drift::GpuModel suffix;
    suffix.nodes.push_back(std::move(*combine));
    suffix.nodes.push_back(std::move(model.nodes.back()));
    const auto& inputs = suffix.nodes.front().inputs;
    const auto weights = inputs[2];
    const auto joined = r.joined->id;
    ::ml_drift::CreateGpuModelInfo info{};
    info.precision = ::ml_drift::CalculationsPrecision::kF32;
    info.storage_type = ::ml_drift::TensorStorageType::kBuffer;
    for (auto id : {weights, joined, r.output->id}) {
      suffix.tensors[id] = model.tensors.at(id);
    }
    for (auto id : {weights, joined})
      info.external_mutable_tensors[id] = suffix.tensors.at(id);
    for (const auto& node : suffix.nodes) {
      for (auto id : node.inputs) {
        if (suffix.tensors.contains(id)) continue;
        auto desc = model.tensors.at(id);
        std::vector<uint8_t> bytes(desc.GetMemorySizeInBytes(), 0);
        if (id == inputs[0] || id == inputs[3]) {
          ::ml_drift::TensorFloat32 data;
          data.shape = desc.GetBHWCShape();
          data.data.resize(data.shape.DimensionsProduct(), 0.0f);
          if (id == inputs[0]) {
            // [1, routes, 1, channels]. Only route zero projects to 2.
            std::fill_n(data.data.begin(), data.shape.c, 2.0f);
          } else {
            data.data.front() = 1.0f;
          }
          desc.UploadData(data);
        } else {
          desc.SetData(std::move(bytes));
        }
        suffix.const_tensors[id] = std::move(desc);
      }
    }
    suffix.input_ids_and_refs = {{weights, 0}};
    suffix.output_ids_and_refs = {{joined, 1}};
    auto buffer =
        [device.device() newBufferWithLength:512 * sizeof(float)
                                     options:MTLResourceStorageModeShared];
    ASSERT_TRUE(buffer != nil);
    float* data = static_cast<float*>(buffer.contents);
    std::fill_n(data, 512, 0.0f);
    data[0] = 1.0f;
    ::ml_drift::metal::MetalSpatialTensor routes, result;
    ABSL_ASSERT_OK(::ml_drift::metal::CreateTensorSharedBuffer(
        buffer, suffix.tensors.at(weights), &routes));
    ABSL_ASSERT_OK(::ml_drift::metal::CreateTensorSharedBuffer(
        buffer, suffix.tensors.at(joined), &result));
    ::ml_drift::metal::InferenceContext context;
    ABSL_ASSERT_OK(context.InitFromGpuModel(info, &suffix, &device));
    ABSL_ASSERT_OK(context.SetTensor(weights, &routes));
    ABSL_ASSERT_OK(context.SetTensor(joined, &result));
    auto commands = [[device.device() newCommandQueue] commandBuffer];
    context.EncodeWithCommandBuffer(commands);
    [commands commit];
    [commands waitUntilCompleted];
    ASSERT_TRUE(commands.status == MTLCommandBufferStatusCompleted);
    for (int i = 0; i < 512; ++i) EXPECT_EQ(data[i], 2.0f) << i;
#endif
  }
}

struct FoldWindowGraph : SharedGraph {
  Value* left = NewValue(4);
  Value* right = NewValue(4);
  Value* sum = NewValue(1);
  Value* observed = NewValue(1);

  FoldWindowGraph() : SharedGraph({512, 96, 32, false}, 9, 3, false, true) {
    ::ml_drift::Node* independent;
    ABSL_CHECK_OK(graph.InsertNodeAfter(moe->id, &independent));
    independent->operation.type = ::ml_drift::ToString(Op::kAdd);
    graph.AddConsumer(independent->id, left->id);
    graph.AddConsumer(independent->id, right->id);
    auto* intermediate = NewValue(4);
    graph.SetProducer(independent->id, intermediate->id);
    // This SUM comes after the shared join, but lowers at the independent ADD.
    Add(::ml_drift::ToString(Op::kReduceSum), {intermediate}, {sum})
        ->operation.attributes =
        ::ml_drift::ReduceAttributes{{::ml_drift::Axis::kChannels}};
    ::ml_drift::FullyConnectedAttributes fc;
    fc.weights.shape = ::ml_drift::OHWI(1, 1, 1, 512);
    fc.weights.data.resize(512);
    fc.weights.data.front() = 1;
    Add(::ml_drift::ToString(Op::kFullyConnected), {joined}, {observed})
        ->operation.attributes = std::move(fc);
  }
};

TEST(MoeDecodeTest, IndependentAddThenReduceKeepsRoutedAtMoe) {
  FoldWindowGraph r;
  GpuModel model;
  ASSERT_NO_FATAL_FAILURE(r.LowerShared(
      ModeledM4(), CalculationsPrecision::kF32, false, &model, true));
  auto writes = [&](::ml_drift::ValueId id) {
    return std::find_if(
        model.nodes.begin(), model.nodes.end(), [&](const auto& n) {
          return std::find(n.outputs.begin(), n.outputs.end(), id) !=
                 n.outputs.end();
        });
  };
  const auto routed = writes(r.output->id);
  const auto independent = writes(r.sum->id);
  ASSERT_NE(independent, model.nodes.end());
  EXPECT_NE(independent->name.find("reduce (2 input add)"), std::string::npos);
  ASSERT_NE(routed, model.nodes.end());
  EXPECT_EQ(routed->name, "moe_decode_down_combine");
  EXPECT_LT(routed, independent);
  EXPECT_LT(independent, writes(r.joined->id));
}

TEST(MoeDecodeBitwiseTest, RouteWeightsOverlapIndependentSum) {
#ifdef MOE_EXECUTE_METAL
  ::ml_drift::metal::MetalDevice device;
  const auto& gpu = device.GetInfo();
#else
  auto gpu = ModeledM4();
  gpu.metal_info.image2d_max_width = gpu.metal_info.image2d_max_height = 16384;
#endif
  for (bool main : {true, false}) {
    FoldWindowGraph r;
    ::ml_drift::GpuModel model;
    ASSERT_NO_FATAL_FAILURE(
        r.LowerShared(gpu, ::ml_drift::CalculationsPrecision::kF32, false,
                      &model, true, main));
    ASSERT_EQ(model.output_ids_and_refs.size(), 2u);
    const auto args = r.graph.FindInputs(r.moe->id);
    const auto routes = args[1]->id;
    ASSERT_EQ(model.tensors.at(r.sum->id).GetStorageType(),
              ::ml_drift::TensorStorageType::kSingleTexture2D);
    ASSERT_EQ(model.tensors.at(routes).GetStorageType(),
              ::ml_drift::TensorStorageType::kBuffer);
    const auto writes_sum = std::find_if(
        model.nodes.begin(), model.nodes.end(), [&](const auto& n) {
          return std::find(n.outputs.begin(), n.outputs.end(), r.sum->id) !=
                 n.outputs.end();
        });
    ASSERT_NE(writes_sum, model.nodes.end());
    // This is also checked in the host graph binary. On Metal continue to
    // dispatch and read the stored scalar even if the ordering regresses.
    EXPECT_TRUE(std::none_of(writes_sum, model.nodes.end(), [&](const auto& n) {
      return std::find(n.inputs.begin(), n.inputs.end(), routes) !=
             n.inputs.end();
    }));
#ifdef MOE_EXECUTE_METAL
    for (auto* v : r.graph.inputs()) {
      v = r.StoredInput(v);
      if (v->id == routes) continue;
      auto& desc = model.tensors.at(v->id);
      if (v->tensor.type == ::ml_drift::DataType::kUint8) {
        // Prepacked I4O4 tiles use biased nibbles. Only expert zero,
        // input zero, output zero has a nonzero coefficient (+1).
        std::vector<uint8_t> bytes(desc.GetMemorySizeInBytes(), 0x88);
        if (v == args[3] || v == args[5] || v == args[7]) bytes[0] = 0x89;
        desc.SetData(std::move(bytes));
      } else if (v == args[2]) {
        ::ml_drift::TensorInt32 ids;
        ids.shape = desc.GetBHWCShape();
        ids.data = {0, 1, 2};
        desc.UploadData(ids);
      } else {
        ::ml_drift::TensorFloat32 t;
        t.shape = desc.GetBHWCShape();
        t.data.resize(t.shape.DimensionsProduct());
        if (v == r.hidden || v == r.left || v == r.right) t.data[0] = 1;
        if (v == args[4] || v == args[6] || v == args[8] || v == args[9]) {
          std::fill(t.data.begin(), t.data.end(),
                    v == args[4]   ? 32.f
                    : v == args[8] ? 0.0625f
                                   : 1.f);
        }
        desc.UploadData(t);
      }
      model.const_tensors[v->id] = std::move(desc);
      model.tensors.erase(v->id);
    }
    model.input_ids_and_refs = {{routes, 0}};
    ::ml_drift::CreateGpuModelInfo info{};
    info.precision = ::ml_drift::CalculationsPrecision::kF32;
    info.storage_type = ::ml_drift::TensorStorageType::kBuffer;
    // Bind the SUM texture and the route buffer to byte zero of one allocation.
    for (auto id : {routes, r.sum->id})
      info.external_mutable_tensors[id] = model.tensors.at(id);
    const NSUInteger alignment = [device.device()
        minimumLinearTextureAlignmentForPixelFormat:MTLPixelFormatR32Float];
    const NSUInteger bytes = std::max<NSUInteger>(alignment, 4 * sizeof(float));
    auto buffer =
        [device.device() newBufferWithLength:bytes
                                     options:MTLResourceStorageModeShared];
    ASSERT_TRUE(buffer != nil);
    float* data = static_cast<float*>(buffer.contents);
    std::fill_n(data, 4, 0.f);
    data[0] = 1.f;
    ::ml_drift::metal::MetalSpatialTensor route_view, sum_view;
    ABSL_ASSERT_OK(::ml_drift::metal::CreateTensorSharedBuffer(
        buffer, model.tensors.at(routes), &route_view, 0));
    ABSL_ASSERT_OK(::ml_drift::metal::CreateTensorSharedImage2DBuffer(
        buffer, model.tensors.at(r.sum->id), alignment, &sum_view, 0));
    ::ml_drift::metal::InferenceContext ctx;
    ABSL_ASSERT_OK(ctx.InitFromGpuModel(info, &model, &device));
    ABSL_ASSERT_OK(ctx.SetTensor(routes, &route_view));
    ABSL_ASSERT_OK(ctx.SetTensor(r.sum->id, &sum_view));
    auto commands = [[device.device() newCommandQueue] commandBuffer];
    ctx.EncodeWithCommandBuffer(commands);
    [commands commit];
    [commands waitUntilCompleted];
    ASSERT_TRUE(commands.status == MTLCommandBufferStatusCompleted);
    EXPECT_EQ(data[0], 2.f);
    ::ml_drift::TensorFloat32 result;
    ABSL_ASSERT_OK(ctx.GetOutputTensor(r.observed->id, &result));
    EXPECT_EQ(result.data, (std::vector<float>{2.f}));
#endif
  }
}

struct LinkedReadGraph : SharedGraph {
  Value* scalar = NewValue(1);
  Value* x = NewValue(192);
  Value* w = NewValue(192);
  Value* e = NewValue(192);
  Value* observed = NewValue(1);

  explicit LinkedReadGraph(bool write_after_join = false)
      : SharedGraph({192, 96, 32, false}, 9, 3) {
    MoveRoutedBeforeAdd();
    ::ml_drift::Node* writer;
    const ::ml_drift::Node* anchor =
        write_after_join ? graph.FindProducer(joined->id) : moe;
    ABSL_CHECK_OK(graph.InsertNodeAfter(anchor->id, &writer));
    writer->operation.type = ::ml_drift::ToString(Op::kFullyConnected);
    ::ml_drift::FullyConnectedAttributes fc;
    fc.weights.shape = ::ml_drift::OHWI(192, 1, 1, 1);
    fc.weights.data.assign(192, 2.f);
    writer->operation.attributes = std::move(fc);
    graph.AddConsumer(writer->id, scalar->id);
    graph.SetProducer(writer->id, w->id);
    Add(::ml_drift::ToString(Op::kAdd), {joined, x}, {e});
    ::ml_drift::FullyConnectedAttributes observe;
    observe.weights.shape = ::ml_drift::OHWI(1, 1, 1, 192);
    observe.weights.data.assign(192, 0.f);
    observe.weights.data[0] = 1.f;
    Add(::ml_drift::ToString(Op::kFullyConnected), {e}, {observed})
        ->operation.attributes = std::move(observe);
  }

  void CheckOrder(const GpuModel& model, bool stock) {
    const auto reader =
        std::find_if(model.nodes.begin(), model.nodes.end(),
                     [&](const auto& n) { return n.outputs.front() == e->id; });
    const auto writer =
        std::find_if(model.nodes.begin(), model.nodes.end(),
                     [&](const auto& n) { return n.outputs.front() == w->id; });
    ASSERT_NE(reader, model.nodes.end());
    ASSERT_NE(writer, model.nodes.end());
    EXPECT_LT(reader, writer);
    EXPECT_NE(std::find(reader->inputs.begin(), reader->inputs.end(), x->id),
              reader->inputs.end());
    EXPECT_EQ(reader->name, stock ? "moe_scale_with_batch_ids -> add -> add"
                                  : "moe_decode_down_combine -> add -> add");
    if (!stock) {
      const auto gate = std::find_if(
          model.nodes.begin(), model.nodes.end(),
          [](const auto& n) { return n.name == "moe_decode_gate_up"; });
      ASSERT_NE(gate, model.nodes.end());
      EXPECT_EQ(gate->outputs.size(), 1u);
    }
  }
};

// Both binaries lower the graph on a modeled M4. A writer of X's possible
// backing store blocks the fold, even across three ABS links. The writer-free
// control must fold with the very same external side read.
TEST(MoeDecodeTest, LinkedConsumerWithExternalSideRead) {
  LinkedReadGraph r;
  GpuModel model;
  ASSERT_NO_FATAL_FAILURE(r.LowerShared(
      ModeledM4(), CalculationsPrecision::kF32, false, &model, true));
  r.CheckOrder(model, false);
  for (bool writer_present : {true, false}) {
    SCOPED_TRACE(writer_present);
    LinkedReadGraph chain;
    if (!writer_present) {
      const auto writer = chain.graph.FindProducer(chain.w->id)->id;
      ABSL_ASSERT_OK(chain.graph.DeleteNode(writer));
      ABSL_ASSERT_OK(chain.graph.DeleteValue(chain.scalar->id));
      ABSL_ASSERT_OK(chain.graph.DeleteValue(chain.w->id));
    }
    auto* add = chain.graph.FindProducer(chain.e->id);
    auto* parent = chain.graph.FindProducer(chain.joined->id);
    auto* value = chain.joined;
    for (int i = 0; i < 3; ++i) {
      SharedGraph::Node* next;
      ABSL_ASSERT_OK(chain.graph.InsertNodeAfter(parent->id, &next));
      next->operation.type = ToString(SharedGraph::Op::kAbs);
      chain.graph.AddConsumer(next->id, value->id);
      value = chain.NewValue(192);
      chain.graph.SetProducer(next->id, value->id);
      parent = next;
    }
    ABSL_ASSERT_OK(
        chain.graph.ReplaceInput(add->id, chain.joined->id, value->id));
    GpuModel linked;
    ASSERT_NO_FATAL_FAILURE(chain.LowerShared(
        ModeledM4(), CalculationsPrecision::kF32, false, &linked, true));
    const auto gate = std::find_if(
        linked.nodes.begin(), linked.nodes.end(),
        [](const auto& n) { return n.name == "moe_decode_gate_up"; });
    ASSERT_NE(gate, linked.nodes.end());
    EXPECT_EQ(gate->outputs.size(), writer_present ? 1u : 3u);
  }
}

// Both binaries check modeled selection. Bound the read as far as the linked
// ADD's original position, including the gap after the join. With the writer
// gone, exposing the linked ADD's own destination must also prevent folding.
TEST(MoeDecodeTest, LinkedConsumerCoversPostJoinGapAndDestination) {
  for (bool expose_destination : {false, true}) {
    LinkedReadGraph r(/*write_after_join=*/true);
    if (expose_destination) {
      ABSL_ASSERT_OK(r.graph.DeleteNode(r.graph.FindProducer(r.w->id)->id));
      ABSL_ASSERT_OK(r.graph.DeleteValue(r.scalar->id));
      ABSL_ASSERT_OK(r.graph.DeleteValue(r.w->id));
      r.graph.AddKnownGraphOutput(r.e);
    }
    GpuModel model;
    ASSERT_NO_FATAL_FAILURE(r.LowerShared(
        ModeledM4(), CalculationsPrecision::kF32, false, &model, true));
    for (const auto& n : model.nodes)
      if (n.name == "moe_decode_gate_up") EXPECT_EQ(n.outputs.size(), 1u);
  }
}

// Host and Mac both check the emitted schedule on a modeled M4. The first
// shared FC reads manager-bound weights before the MoE. Its read would move
// to the join, crossing this independent FC's externally visible store.
// Moving the writer past the join leaves the same bindings eligible.
TEST(MoeDecodeTest, SharedWeightReadCannotCrossPreMoeWriter) {
  for (bool crosses : {true, false}) {
    SharedGraph r({192, 96, 32, true}, 9, 3);
    const auto* glu = r.graph.FindProducer(r.shared_hidden->id);
    const auto* fc = r.graph.FindProducer(r.graph.FindInputs(glu->id)[0]->id);
    // A graph constant inside the interval supplies bytes at lowering time.
    // It has no runtime store that could alias the gate's weights.
    SharedGraph::Node* literal;
    ABSL_ASSERT_OK(r.graph.InsertNodeAfter(r.moe->id, &literal));
    literal->operation.type = ToString(SharedGraph::Op::kConstant);
    ::ml_drift::ConstTensorAttributes attr;
    TensorFloat32 row;
    row.shape = r.row->tensor.shape;
    row.data.assign(192, 0.25f);
    attr.tensor = std::move(row);
    literal->operation.attributes = std::move(attr);
    r.constants.erase(r.row->id);
    r.graph.SetProducer(literal->id, r.row->id);
    auto* anchor = crosses ? fc : r.graph.FindProducer(r.joined->id);
    SharedGraph::Node* writer;
    ABSL_ASSERT_OK(r.graph.InsertNodeAfter(anchor->id, &writer));
    writer->operation.type = ToString(SharedGraph::Op::kFullyConnected);
    ::ml_drift::FullyConnectedAttributes a;
    a.weights.shape = ::ml_drift::OHWI(192, 1, 1, 1);
    a.weights.data.assign(192, 2.f);
    writer->operation.attributes = std::move(a);
    r.graph.AddConsumer(writer->id, r.NewValue(1)->id);
    auto* destination = r.NewValue(192);
    r.graph.SetProducer(writer->id, destination->id);
    GpuModel model;
    ASSERT_NO_FATAL_FAILURE(
        r.LowerShared(ModeledM4(), CalculationsPrecision::kF32, false, &model));
    const auto gate = std::find_if(
        model.nodes.begin(), model.nodes.end(),
        [](const auto& n) { return n.name == "moe_decode_gate_up"; });
    ASSERT_NE(gate, model.nodes.end());
    EXPECT_EQ(gate->outputs.size(), crosses ? 1u : 3u);
  }
}

// Both binaries inspect the pin's emitted dispatches on a modeled M4. Stock
// pulls token * row into the row's FC before any matched branch. An external
// writer there could alias the graph-input token. Check that the linked read
// stays before it, and that removing just the writer restores the fold.
TEST(MoeDecodeTest, LinkedRowReadCannotCrossOutsideWriter) {
  for (bool writer_present : {false, true}) {
    for (bool stock : {false, true}) {
      SharedGraph r({192, 96, 32, true}, 9, 3);
      r.options.enable_moe_decode_fusion = !stock;
      auto* token_copy = r.graph.FindProducer(r.hidden->id);
      const auto source = r.graph.FindInputs(token_copy->id).front()->id;
      ABSL_ASSERT_OK(r.graph.DeleteNode(token_copy->id));
      ABSL_ASSERT_OK(r.graph.DeleteValue(source));
      r.stored_inputs.erase(source);
      r.constants.erase(r.row->id);
      auto* routes = r.graph.FindInputs(r.moe->id)[1];
      ::ml_drift::Node* anchor = r.graph.FindProducer(routes->id);
      auto insert_fc = [&](::ml_drift::Value* destination) {
        ::ml_drift::Node* fc;
        ABSL_ASSERT_OK(r.graph.InsertNodeAfter(anchor->id, &fc));
        fc->operation.type =
            ::ml_drift::ToString(::ml_drift::OperationType::kFullyConnected);
        ::ml_drift::FullyConnectedAttributes a;
        a.weights.shape = ::ml_drift::OHWI(192, 1, 1, 1);
        a.weights.data.assign(192, 2.f);
        fc->operation.attributes = std::move(a);
        r.graph.AddConsumer(fc->id, r.NewValue(1)->id);
        r.graph.SetProducer(fc->id, destination->id);
        anchor = fc;
      };
      ASSERT_NO_FATAL_FAILURE(insert_fc(r.row));
      ::ml_drift::Value* w = nullptr;
      if (writer_present) {
        w = r.NewValue(192);
        ASSERT_NO_FATAL_FAILURE(insert_fc(w));
      }
      const auto product =
          r.graph.FindOutputs(r.graph.FindConsumers(r.row->id).front()->id)
              .front()
              ->id;
      ::ml_drift::GpuModel model;
      ASSERT_NO_FATAL_FAILURE(r.LowerShared(
          ModeledM4(), ::ml_drift::CalculationsPrecision::kF32, false, &model));
      if (!stock) {
        const auto gate = std::find_if(
            model.nodes.begin(), model.nodes.end(),
            [](const auto& n) { return n.name == "moe_decode_gate_up"; });
        ASSERT_NE(gate, model.nodes.end());
        EXPECT_EQ(gate->outputs.size(), writer_present ? 1u : 3u);
      }
      if (!writer_present) continue;
      auto writes = [&](::ml_drift::ValueId id) {
        return std::find_if(
            model.nodes.begin(), model.nodes.end(),
            [&](const auto& n) { return n.outputs.front() == id; });
      };
      const auto reader = writes(product);
      const auto writer = writes(w->id);
      ASSERT_NE(reader, model.nodes.end());
      ASSERT_NE(writer, model.nodes.end());
      EXPECT_LT(reader, writer);
      EXPECT_NE(
          std::find(reader->inputs.begin(), reader->inputs.end(), r.hidden->id),
          reader->inputs.end());
    }
  }
}

TEST(MoeDecodeBitwiseTest, LinkedConsumerReadsBeforeAliasedWriter) {
#ifdef MOE_EXECUTE_METAL
  ::ml_drift::metal::MetalDevice device;
  const auto& gpu = device.GetInfo();
#else
  const auto gpu = ModeledM4();
#endif
  for (int mode : {-1, 0, 1}) {
    LinkedReadGraph r;
    r.options.enable_moe_decode_fusion = mode != -1;
    ::ml_drift::GpuModel model;
    ASSERT_NO_FATAL_FAILURE(r.LowerShared(
        gpu, ::ml_drift::CalculationsPrecision::kF32, mode == 0, &model, true));
    r.CheckOrder(model, mode == -1);
#ifdef MOE_EXECUTE_METAL
    const auto inputs = r.graph.FindInputs(r.moe->id);
    for (auto* v : r.graph.inputs()) {
      v = r.StoredInput(v);
      if (v == r.x) continue;
      auto& desc = model.tensors.at(v->id);
      if (v->tensor.type == ::ml_drift::DataType::kUint8) {
        desc.SetData(std::vector<uint8_t>(desc.GetMemorySizeInBytes(), 0x88));
      } else if (v == inputs[2]) {
        ::ml_drift::TensorInt32 ids;
        ids.shape = desc.GetBHWCShape();
        ids.data = {0, 1, 2};
        desc.UploadData(ids);
      } else {
        ::ml_drift::TensorFloat32 values;
        values.shape = desc.GetBHWCShape();
        values.data.assign(values.shape.DimensionsProduct(), 1.f);
        desc.UploadData(values);
      }
      model.const_tensors[v->id] = std::move(desc);
      model.tensors.erase(v->id);
    }
    model.input_ids_and_refs = {{r.x->id, 0}};
    ::ml_drift::CreateGpuModelInfo info{};
    info.precision = ::ml_drift::CalculationsPrecision::kF32;
    info.storage_type = ::ml_drift::TensorStorageType::kBuffer;
    for (auto id : {r.x->id, r.w->id}) {
      ASSERT_EQ(model.tensors.at(id).GetStorageType(),
                ::ml_drift::TensorStorageType::kBuffer);
      info.external_mutable_tensors[id] = model.tensors.at(id);
    }
    auto buffer =
        [device.device() newBufferWithLength:192 * sizeof(float)
                                     options:MTLResourceStorageModeShared];
    ASSERT_TRUE(buffer != nil);
    auto* data = static_cast<float*>(buffer.contents);
    std::fill_n(data, 192, 1.f);
    ::ml_drift::metal::MetalSpatialTensor x, w;
    ABSL_ASSERT_OK(::ml_drift::metal::CreateTensorSharedBuffer(
        buffer, model.tensors.at(r.x->id), &x, 0));
    ABSL_ASSERT_OK(::ml_drift::metal::CreateTensorSharedBuffer(
        buffer, model.tensors.at(r.w->id), &w, 0));
    ::ml_drift::metal::InferenceContext ctx;
    ABSL_ASSERT_OK(ctx.InitFromGpuModel(info, &model, &device));
    ABSL_ASSERT_OK(ctx.SetTensor(r.x->id, &x));
    ABSL_ASSERT_OK(ctx.SetTensor(r.w->id, &w));
    auto commands = [[device.device() newCommandQueue] commandBuffer];
    ctx.EncodeWithCommandBuffer(commands);
    [commands commit];
    [commands waitUntilCompleted];
    ASSERT_TRUE(commands.status == MTLCommandBufferStatusCompleted);
    ::ml_drift::TensorFloat32 result;
    ABSL_ASSERT_OK(ctx.GetOutputTensor(r.observed->id, &result));
    EXPECT_EQ(result.data, (std::vector<float>{1.f}));
    for (int i = 0; i < 192; ++i) EXPECT_EQ(data[i], 2.f);
#endif
  }
}

// Both binaries check selection. Token, IDs, route weights and the gate row
// can all be external reads. A second consumer still needs the routed edge.
TEST(MoeDecodeTest, SharedFoldAllowsExternalReadsAndRequiresSingleUse) {
  for (bool extra_use : {false, true}) {
    SharedGraph r({192, 96, 32, true}, 9, 3);
    const auto inputs = r.graph.FindInputs(r.moe->id);
    for (int i = 0; i < 3; ++i) r.graph.AddKnownGraphOutput(inputs[i]);
    r.constants.erase(r.row->id);
    if (extra_use) {
      auto* copy = r.NewValue(192);
      r.Add(ToString(SharedGraph::Op::kSoftmax), {r.output}, {copy})
          ->operation.attributes =
          ::ml_drift::SoftmaxAttributes{::ml_drift::Axis::kChannels};
    }
    GpuModel model;
    ASSERT_NO_FATAL_FAILURE(
        r.LowerShared(ModeledM4(), CalculationsPrecision::kF32, false, &model));
    const auto gate = std::find_if(
        model.nodes.begin(), model.nodes.end(),
        [](const auto& n) { return n.name == "moe_decode_gate_up"; });
    ASSERT_NE(gate, model.nodes.end());
    EXPECT_EQ(gate->outputs.size(), extra_use ? 1u : 3u);
  }
}

TEST(MoeDecodeTest, SharedExpertSwitchIgnoredOffMetal) {
  for (auto api : {::ml_drift::GpuApi::kOpenCl, ::ml_drift::GpuApi::kWebGpu}) {
    const auto gpu = ModeledAdreno(api);
    for (bool enabled : {false, true}) {
      SharedGraph layer({192, 96, 32, false}, 9, 3);
      layer.options.enable_moe_decode_fusion = enabled;
      GpuModel model;
      ASSERT_NO_FATAL_FAILURE(
          layer.LowerShared(gpu, CalculationsPrecision::kF32, false, &model));
      EXPECT_TRUE(std::none_of(
          model.nodes.begin(), model.nodes.end(),
          [](const auto& n) { return n.name.find("moe_decode_") == 0; }));
    }
  }
}

// A tile that is not a multiple of its fitting subtile would write past the
// shared result row, so it is rejected.
TEST(MoeDecodeTest, SharedExpertTileMustHoldWholeSubtiles) {
  SharedProjection projection{};
  projection.rows = 4;
  EXPECT_TRUE(SharedTileFits(projection, 16, 16));
  EXPECT_TRUE(SharedTileFits(projection, 4, 16));
  EXPECT_FALSE(SharedTileFits(projection, 14, 16));
}

void ExpectSameProgram(const GpuModel& reference, const GpuModel& candidate) {
  ASSERT_EQ(reference.nodes.size(), candidate.nodes.size());
  EXPECT_EQ(reference.input_ids_and_refs, candidate.input_ids_and_refs);
  EXPECT_EQ(reference.output_ids_and_refs, candidate.output_ids_and_refs);
  for (size_t i = 0; i < reference.nodes.size(); ++i) {
    EXPECT_EQ(reference.nodes[i].name, candidate.nodes[i].name);
    EXPECT_EQ(reference.nodes[i].inputs, candidate.nodes[i].inputs);
    EXPECT_EQ(reference.nodes[i].outputs, candidate.nodes[i].outputs);
    EXPECT_EQ(reference.nodes[i].gpu_operation->code_,
              candidate.nodes[i].gpu_operation->code_);
  }
}

void ExpectStockProgram(SharedGraph& r, const ::ml_drift::GpuInfo& gpu,
                        ::ml_drift::CreateGpuModelInfo& info,
                        const GpuModel& candidate) {
  LiteRtOpSelector stock(&info, &gpu);
  GpuModel reference;
  ABSL_ASSERT_OK(
      ::ml_drift::GraphToGpuModel(r.graph, info, gpu, &reference, &stock));
  ExpectSameProgram(reference, candidate);
}

TEST(MoeDecodeTest, SelectorRejectsOversizedFcGroup) {
  SharedGraph r({192, 96, 32, false}, 9, 3);
  auto gpu = ModeledM4();
  gpu.metal_info.max_work_group_size_y = 4;
  ASSERT_TRUE(IsDecodeMetalDevice(gpu, 3));
  r.Add(::ml_drift::ToString(SharedGraph::Op::kSoftmax), {r.joined},
        {r.NewValue(192)})
      ->operation.attributes =
      ::ml_drift::SoftmaxAttributes{::ml_drift::Axis::kChannels};
  ::ml_drift::CreateGpuModelInfo info{};
  info.precision = ::ml_drift::CalculationsPrecision::kF32;
  info.storage_type = ::ml_drift::TensorStorageType::kBuffer;
  MetalMoeOpSelector selector(&info, &gpu, &r.context);
  ::ml_drift::GpuModel model;
  auto status =
      ::ml_drift::GraphToGpuModel(r.graph, info, gpu, &model, &selector);
  ABSL_ASSERT_OK(status);
  EXPECT_EQ(selector.selection().routed, 0);
  ExpectStockProgram(r, gpu, info, model);
}

TEST(MoeDecodeTest, SelectorRejectsPartialSharedSubtile) {
  // Keep the FC's real descriptors and reduction width. Only the down FC's
  // proposed X/Y changes: fourteen columns with room for three per subtile.
  auto odd_group = +[](const ::ml_drift::GpuInfo& gpu,
                       ::ml_drift::CalculationsPrecision precision,
                       const ::ml_drift::TensorDescriptor& src,
                       const ::ml_drift::TensorDescriptor& ids,
                       const ::ml_drift::TensorDescriptor& dst,
                       const ::ml_drift::ExternalWeights& weights,
                       const ::ml_drift::TensorDescriptor* bias,
                       const ::ml_drift::BHWC* shape) {
    auto fc = ::ml_drift::CreateFullyConnectedWeightsBatchIds(
        gpu, precision, src, ids, dst, weights, bias, shape);
    if (fc.ok() && weights.shape.o == 112) {
      EXPECT_GE(fc->work_group_size_.y, 4);
      fc->work_group_size_ =
          ::ml_drift::int3(14, fc->work_group_size_.y / 4, 1);
    }
    return fc;
  };
  for (bool odd : {false, true}) {
    SharedGraph r({112, 64, 16, false}, 9, 1);
    ASSERT_NO_FATAL_FAILURE(r.PreparePrivateWeights());
    r.Add(::ml_drift::ToString(SharedGraph::Op::kSoftmax), {r.joined},
          {r.NewValue(112)})
        ->operation.attributes =
        ::ml_drift::SoftmaxAttributes{::ml_drift::Axis::kChannels};
    const auto gpu = ModeledM4();
    ::ml_drift::CreateGpuModelInfo info{};
    info.precision = ::ml_drift::CalculationsPrecision::kF32;
    info.storage_type = ::ml_drift::TensorStorageType::kBuffer;
    MetalMoeOpSelector selector(
        &info, &gpu, &r.context, &r.constants, &r.fc_weights,
        odd ? odd_group : ::ml_drift::CreateFullyConnectedWeightsBatchIds);
    ::ml_drift::GpuModel model;
    auto status =
        ::ml_drift::GraphToGpuModel(r.graph, info, gpu, &model, &selector);
    if (odd) {
      ABSL_ASSERT_OK(status);
      EXPECT_EQ(selector.selection().routed, 0);
      ExpectStockProgram(r, gpu, info, model);
      EXPECT_EQ(selector.selection().folded, 0);
    } else {
      ABSL_ASSERT_OK(status);
      EXPECT_EQ(selector.selection().folded, 1);
    }
  }
}

TEST(MoeDecodeTest, RoutedPerRowWithSharedExpert) {
  for (const auto widths : {std::pair{2048, 512}, std::pair{512, 512},
                            std::pair{512, 1024}, std::pair{192, 96}}) {
    const auto [hidden, intermediate] = widths;
    SharedGraph r({hidden, intermediate, 32, false, true}, 9, 3);
    r.SetRoutedScaleGroups(1, 1, 1);
    GpuModel model;
    ASSERT_NO_FATAL_FAILURE(
        r.LowerShared(ModeledM4(), CalculationsPrecision::kF16, false, &model));
    EXPECT_EQ(std::count_if(model.nodes.begin(), model.nodes.end(),
                            [](const auto& n) {
                              return n.name.find("moe_decode_") !=
                                     std::string::npos;
                            }),
              2);
    EXPECT_EQ(model.nodes.size(), 2u);
  }
}

TEST(MoeDecodeTest, DownScaleBlockMustSpanWholeSlices) {
  SharedGraph r({192, 96, 32, false, true}, 9, 3);
  // A six-channel block splits a decode slice and must decline decode.
  r.SetRoutedScaleGroups(1, 1, 16);
  GpuModel model;
  ASSERT_NO_FATAL_FAILURE(
      r.LowerShared(ModeledM4(), CalculationsPrecision::kF16, false, &model));
  EXPECT_TRUE(
      std::none_of(model.nodes.begin(), model.nodes.end(), [](const auto& n) {
        return n.name.find("moe_decode_") != std::string::npos;
      }));
}

#ifdef MOE_EXECUTE_METAL
void CheckPrivateManagerTotals(bool enabled, bool selected) {
  MlDriftDelegateOptions options;
  options.enable_moe_decode_fusion = enabled;
  ::ml_drift::metal::MetalDevice device;
  GpuBackendMetal backend(
      &device, kGpuDelegateWaitTypePassive, [device.device() newCommandQueue],
      /*enable_residency_set=*/false, options.enable_moe_decode_fusion);
  const auto gpu = backend.metal_device()->GetInfo();
  ::ml_drift::CreateGpuModelInfo info{};
  info.precision = CalculationsPrecision::kF32;
  info.storage_type = ::ml_drift::TensorStorageType::kBuffer;
  std::vector<std::unique_ptr<GpuInferenceContext>> contexts;
  auto open = [&](bool share) {
    ::ml_drift::GraphFloat32 graph;
    auto* src = graph.NewValue();
    auto* dst = graph.NewValue();
    src->tensor.type = ::ml_drift::DataType::kFloat32;
    src->tensor.shape = BHWC(1, 1, 1, 32);
    dst->tensor = src->tensor;
    auto* node = graph.NewNode();
    node->operation.type = ToString(SharedGraph::Op::kAbs);
    graph.AddConsumer(node->id, src->id);
    graph.SetProducer(node->id, dst->id);
    GpuModel model;
    LiteRtOpSelector stock(&info, &gpu);
    ABSL_ASSERT_OK(
        ::ml_drift::GraphToGpuModel(graph, info, gpu, &model, &stock));
    auto& desc = model.tensors.at(src->id);
    desc.SetData(std::vector<uint8_t>(desc.GetMemorySizeInBytes(), 0));
    model.const_tensors[src->id] = std::move(desc);
    model.tensors.erase(src->id);
    model.input_ids_and_refs.clear();
    auto open_private = [&] {
      if (selected) return backend.CreateMoeDecodeInferenceContext(info, model);
      // The same two-argument factory used for GPU weight conversion.
      return static_cast<GpuBackend&>(backend).CreateInferenceContext(info,
                                                                      model);
    };
    auto ctx = share
                   ? backend.CreateInferenceContext(info, model, nullptr, true)
                   : open_private();
    ABSL_ASSERT_OK(ctx.status());
    contexts.push_back(std::move(*ctx));
  };
  auto totals = [&]() {
    return std::array<uint64_t, 2>{
        backend.GetSizeOfMemoryAllocatedForIntermediateTensors().value(),
        backend.GetSizeOfMemoryAllocatedForConstantTensors().value()};
  };
  ASSERT_NO_FATAL_FAILURE(open(true));
  const auto single = totals();
  ASSERT_GT(single[0], 0u);
  ASSERT_GT(single[1], 0u);
  ASSERT_NO_FATAL_FAILURE(open(true));
  const std::array<uint64_t, 2> shared = {
      backend.memory_manager().GetIntermediateTensorsSize(),
      backend.memory_manager().GetConstantTensorsSize()};
  EXPECT_EQ(totals(), shared);
  for (int i = 1; i <= 2; ++i) {
    ASSERT_NO_FATAL_FAILURE(open(false));
    const int counted = enabled && selected ? i : 0;
    EXPECT_EQ(totals(),
              (std::array<uint64_t, 2>{shared[0] + counted * single[0],
                                       shared[1] + counted * single[1]}));
  }
  contexts.erase(contexts.begin() + 2);
  EXPECT_EQ(totals(), (std::array<uint64_t, 2>{
                          shared[0] + (enabled && selected ? single[0] : 0),
                          shared[1] + (enabled && selected ? single[1] : 0)}));
  contexts.clear();
  EXPECT_EQ(totals(), shared);
}

TEST(MoeDecodeTest, LivePrivateManagersContributeToBackendTotals) {
  CheckPrivateManagerTotals(true, /*selected=*/true);
}

TEST(MoeDecodeTest, DisabledFusionUsesStockPrivateManagerAccounting) {
  CheckPrivateManagerTotals(false, /*selected=*/false);
}

TEST(MoeDecodeTest, WeightConversionUsesStockPrivateManagerAccounting) {
  CheckPrivateManagerTotals(true, /*selected=*/false);
}

// The device half of LinkedTailBufferBudget. The routed down kernel binds
// 12 + adds buffers and one uniforms buffer. With this device's limits the
// delegate selects the routed program exactly where it compiles on the device,
// and the stock program it lowers instead compiles in every case.
TEST(MoeDecodeTest, LinkedTailBufferBudgetOnDevice) {
  ::ml_drift::metal::MetalDevice device;
  const auto& gpu = device.GetInfo();
  ASSERT_TRUE(IsDecodeMetalDevice(gpu, 1));
  ASSERT_EQ(gpu.GetMaxBufferArguments(), 31);
  for (const auto& [adds, argument_buffer] :
       {std::pair{18, false}, {19, false}, {22, false}, {22, true}}) {
    SCOPED_TRACE(::testing::Message()
                 << adds << " adds, argument buffer " << argument_buffer);
    const bool fits = adds == 18 || argument_buffer;
    const int count = adds;
    auto extend = [count](SharedGraph& layer) {
      auto* edge = layer.joined;
      for (int i = 0; i < count; ++i) {
        auto* next = layer.NewValue(192);
        layer.Add(ToString(SharedGraph::Op::kAdd), {edge, layer.NewValue(192)},
                  {next});
        edge = next;
      }
      layer
          .Add(ToString(SharedGraph::Op::kSoftmax), {edge},
               {layer.NewValue(192)})
          ->operation.attributes =
          ::ml_drift::SoftmaxAttributes{::ml_drift::Axis::kChannels};
    };
    ::ml_drift::CreateGpuModelInfo info{};
    info.storage_type = ::ml_drift::TensorStorageType::kBuffer;
    info.precision = CalculationsPrecision::kF16;
    info.hints.use_metal_argument_buffers = argument_buffer;
    {
      // The delegate's choice, made with the device's own GPU information.
      SharedGraph layer({192, 96, 32, true, true}, 16, 4, true, false, true);
      extend(layer);
      auto delegate_info = info;
      std::vector<ManagerTensor> manager;
      layer.BindWeightDescriptors(delegate_info, true, manager);
      CacheTestBackend backend(gpu);
      backend.expect_decode = backend.expect_fold = fits;
      MlDriftDelegateData data{};
      data.options = std::make_unique<MlDriftDelegateOptions>();
      data.options->enable_moe_decode_fusion = true;
      data.options->enable_constant_tensors_sharing = true;
      DelegateKernelTestPeer kernel(&data, &backend);
      kernel.SetSharedConstantIds(layer.constants);
      ABSL_ASSERT_OK(kernel.InitInferenceContext(&layer.context, nullptr,
                                                 delegate_info, &layer.graph));
      EXPECT_EQ(backend.fresh, 1);
    }
    for (bool routed : {true, false}) {
      // The routed program and the stock program, compiled on the device.
      SCOPED_TRACE(routed ? "routed program" : "stock program");
      SharedGraph layer({192, 96, 32, true, true}, 16, 4, true, false, true);
      extend(layer);
      auto lower_info = info;
      std::vector<ManagerTensor> manager;
      layer.BindWeightDescriptors(lower_info, false, manager);
      LiteRtOpSelector stock(&lower_info, &gpu);
      MetalMoeOpSelector selector(&lower_info, &gpu, &layer.context,
                                  &layer.constants, &layer.fc_weights);
      GpuModel model;
      ABSL_ASSERT_OK(::ml_drift::GraphToGpuModel(
          layer.graph, lower_info, gpu, &model,
          routed ? static_cast<::ml_drift::OpSelector*>(&selector) : &stock));
      // Linked operations extend the name of the routed down dispatch.
      const bool routed_down = std::any_of(
          model.nodes.begin(), model.nodes.end(), [](const auto& n) {
            return n.name.find("moe_decode_down_combine") == 0;
          });
      ASSERT_EQ(routed_down, routed);
      std::vector<TensorFloat32> inputs;
      ASSERT_NO_FATAL_FAILURE(
          PrepareSharedInputs(layer, model, 8727, 4, 16, false, {}, inputs));
      ::ml_drift::metal::InferenceContext context;
      const auto status = context.InitFromGpuModel(lower_info, &model, &device);
      EXPECT_EQ(status.ok(), !routed || fits) << status;
    }
  }
}
#endif

void CheckMutableBroadcast(SharedGraph& graph, ::ml_drift::ValueId side,
                           ::ml_drift::ValueId residual,
                           ::ml_drift::ValueId sink) {
#ifdef MOE_EXECUTE_METAL
  ::ml_drift::metal::MetalDevice device;
  const auto& gpu = device.GetInfo();
  std::array<std::vector<uint8_t>, 2> expected;
#else
  const auto gpu = ModeledM4();
#endif
  for (bool reference : {true, false}) {
    GpuModel model;
    ASSERT_NO_FATAL_FAILURE(
        graph.LowerShared(gpu, CalculationsPrecision::kF16, reference, &model));
    const auto gate = std::find_if(
        model.nodes.begin(), model.nodes.end(),
        [](const auto& n) { return n.name == "moe_decode_gate_up"; });
    ASSERT_NE(gate, model.nodes.end());
    ASSERT_EQ(gate->outputs.size(), reference ? 1u : 3u);
    std::vector<TensorFloat32> inputs;
    ASSERT_NO_FATAL_FAILURE(PrepareSharedInputs(graph, model, 811, 4, 16, false,
                                                {side, residual}, inputs));
    for (auto id : {side, residual}) {
      ASSERT_FALSE(model.const_tensors.contains(id));
      ASSERT_TRUE(std::any_of(model.input_ids_and_refs.begin(),
                              model.input_ids_and_refs.end(),
                              [id](auto input) { return input.first == id; }));
    }
#ifdef MOE_EXECUTE_METAL
    ::ml_drift::CreateGpuModelInfo info{};
    info.precision = CalculationsPrecision::kF16;
    info.storage_type = ::ml_drift::TensorStorageType::kBuffer;
    using Tensor = ::ml_drift::metal::MetalSpatialTensor;
    std::vector<Tensor> bindings(inputs.size());
    std::array<Tensor, 2> side_views;
    for (const auto& [id, index] : model.input_ids_and_refs) {
      auto& desc = model.tensors.at(id);
      info.external_mutable_tensors[id] = desc;
      if (id == side) {
        for (int i = 0; i < 2; ++i) {
          inputs[index].data = i == 0 ? std::vector<float>{0, 0, 0, 0}
                                      : std::vector<float>{8, -8, 16, -16};
          desc.UploadData(inputs[index]);
          ABSL_ASSERT_OK(CreateTensor(device.device(), desc, &side_views[i]));
        }
      } else {
        desc.UploadData(inputs[index]);
        ABSL_ASSERT_OK(CreateTensor(device.device(), desc, &bindings[index]));
      }
    }
    ::ml_drift::metal::InferenceContext ctx;
    ABSL_ASSERT_OK(ctx.InitFromGpuModel(info, &model, &device));
    for (const auto& [id, index] : model.input_ids_and_refs) {
      if (id != side) ABSL_ASSERT_OK(ctx.SetTensor(id, &bindings[index]));
    }
    auto queue = [device.device() newCommandQueue];
    for (int i = 0; i < 2; ++i) {
      ABSL_ASSERT_OK(ctx.SetTensor(side, &side_views[i]));
      auto commands = [queue commandBuffer];
      ctx.EncodeWithCommandBuffer(commands);
      [commands commit];
      [commands waitUntilCompleted];
      ASSERT_EQ(commands.status, MTLCommandBufferStatusCompleted);
      ::ml_drift::TensorDescriptor stored;
      ABSL_ASSERT_OK(
          ctx.GetTensor(sink)->ToDescriptor(&stored, device.device()));
      const auto bytes = stored.GetData();
      ASSERT_EQ(bytes.size(), 4 * 192 * sizeof(uint16_t));
      std::vector<uint8_t> result(bytes.begin(), bytes.end());
      if (reference)
        expected[i] = std::move(result);
      else
        EXPECT_EQ(result, expected[i]);
    }
    ASSERT_NE(expected[0], expected[1]);
#endif
  }
}

// The real decode join is expanded across four positions. The broadcast
// dispatch can absorb the residual add, but cannot link into the join.
TEST(MoeDecodeTest, Qwen4_35B_A3B_BroadcastResidual) {
  using Op = SharedGraph::Op;
#ifdef MOE_EXECUTE_METAL
  ::ml_drift::metal::MetalExecutionEnvironment env;
  const auto& gpu = env.GetGpuInfo();
#else
  const auto gpu = ModeledM4();
#endif
  for (int variant : {0, 1, 2, 3}) {
    const int positions = variant < 2 ? 4 : 1;
    const bool graph_input = variant == 1;
    const bool exposed_product = variant == 3;
    SCOPED_TRACE(variant);
    // Small expert tables let the device exercise the full arithmetic tail.
    SharedGraph r({192, 96, 32, true, true}, 16, 4, true, false, true);
    auto* side = r.NewValue(1);
    side->tensor.shape = BHWC(1, 1, positions, 1);
    if (!graph_input) {
      r.Add(ToString(Op::kReshape), {r.NewValue(positions)}, {side})
          ->operation.attributes =
          ::ml_drift::ReshapeAttributes{side->tensor.shape};
    }
    auto* product = r.NewValue(192);
    auto* residual = r.NewValue(192);
    auto* sum = r.NewValue(192);
    auto* normalized = exposed_product ? sum : r.NewValue(192);
    const BHWC shape(1, 1, positions, 192);
    auto* sink = r.NewValue(192);
    for (auto* v : {product, residual, sum, normalized, sink}) {
      v->tensor.shape = shape;
    }
    r.Add(ToString(Op::kMul), {r.joined, side}, {product});
    r.Add(ToString(Op::kAdd), {product, residual}, {sum});
    if (exposed_product) r.graph.AddKnownGraphOutput(product);
    if (!exposed_product)
      r.Add(ToString(Op::kRmsNorm), {sum}, {normalized})->operation.attributes =
          ::ml_drift::RmsNormAttributes{1e-6f, std::nullopt, std::nullopt};
    r.Add(ToString(Op::kSoftmax), {exposed_product ? sum : normalized}, {sink})
        ->operation.attributes =
        ::ml_drift::SoftmaxAttributes{::ml_drift::Axis::kChannels};

    GpuModel model;
    ASSERT_NO_FATAL_FAILURE(
        r.LowerShared(gpu, CalculationsPrecision::kF16, false, &model,
                      /*external_join=*/false, /*bind_constants=*/true));
    const auto gate = std::find_if(
        model.nodes.begin(), model.nodes.end(),
        [](const auto& n) { return n.name == "moe_decode_gate_up"; });
    if (exposed_product) {
      // The linkable product exposes the routed destination as well.
      EXPECT_EQ(gate, model.nodes.end());
      EXPECT_TRUE(std::any_of(
          model.nodes.begin(), model.nodes.end(), [&](const auto& n) {
            return std::find(n.outputs.begin(), n.outputs.end(), product->id) !=
                   n.outputs.end();
          }));
      continue;
    }
    ASSERT_NE(gate, model.nodes.end());
    // At one position the join already has the output shape. Keep walking
    // through the linkable multiply and decline at the unclassified RMS norm.
    const bool fold = positions == 4;
    ASSERT_EQ(gate->outputs.size(), fold ? 3u : 1u);
    if (positions == 4) {
      const auto join =
          std::find_if(gate, model.nodes.end(), [&](const auto& n) {
            return n.outputs == std::vector<::ml_drift::ValueId>{r.joined->id};
          });
      ASSERT_NE(join, model.nodes.end());
      if (fold) EXPECT_EQ(join->inputs.front(), gate->outputs.front());
      EXPECT_TRUE(std::any_of(join + 1, model.nodes.end(), [&](const auto& n) {
        return n.inputs.size() >= 2 && n.inputs[0] == r.joined->id &&
               n.inputs[1] == side->id;
      }));
      if (graph_input) {
        ASSERT_NO_FATAL_FAILURE(
            CheckMutableBroadcast(r, side->id, residual->id, sink->id));
        continue;
      }
#ifdef MOE_EXECUTE_METAL
      // Lower again without immutable descriptor bindings for execution:
      // ExecuteShared supplies identical weight and activation bytes by ID.
      SharedEdges expected;
      for (bool reference : {true, false}) {
        GpuModel executable;
        ASSERT_NO_FATAL_FAILURE(r.LowerShared(gpu, CalculationsPrecision::kF16,
                                              reference, &executable));
        SharedEdges actual;
        ASSERT_NO_FATAL_FAILURE(ExecuteShared(r, executable, 811, 4, 16, false,
                                              &env, &actual, nullptr, sink));
        if (reference)
          expected = std::move(actual);
        else
          EXPECT_EQ(actual.front(), expected.front());
      }
#endif
    }
  }
}

// Both binaries count gated pairs on a modeled M4 with the original manager
// bindings. The cold engine-open check counts partitions in the real file.
TEST(MoeDecodeTest, Qwen4_35B_A3B_SharedLayerSelection) {
  const std::set<int> common_blocks = {0, 14, 18, 34, 35, 37, 38, 39};
  enum class Binding { kPacked, kPredefined, kImmutable };
  for (auto binding :
       {Binding::kPacked, Binding::kPredefined, Binding::kImmutable}) {
    const std::string name = binding == Binding::kPacked       ? "packed"
                             : binding == Binding::kPredefined ? "predefined"
                                                               : "immutable";
    SCOPED_TRACE(name);
    const bool manager_inputs = binding != Binding::kPacked;
    for (const auto [enabled, block_control] :
         {std::pair{true, false}, {true, true}, {false, false}}) {
      int pairs = 0;
      int folds = 0;
      for (int layer = 0; layer < 40; ++layer) {
        SCOPED_TRACE(layer);
        SharedGraph r({2048, 512, 128, manager_inputs, true}, 256, 8, true,
                      false, true);
        r.options.enable_moe_decode_fusion = enabled;
        bool common = common_blocks.count(layer) != 0;
        if (!common) {
          // The all-block control uses 128-channel gate and 64-channel up
          // blocks on these layers. Each is valid for its own ordinary FC.
          if (block_control)
            r.SetRoutedScaleGroups(16, 32, 4);
          else
            r.SetRoutedScaleGroups(1, 1, 1);
        }
        GpuModel model;
        ASSERT_NO_FATAL_FAILURE(r.LowerShared(
            ModeledM4(), CalculationsPrecision::kF16, false, &model,
            /*external_join=*/false,
            /*bind_constants=*/binding == Binding::kImmutable));
        auto gate = std::find_if(
            model.nodes.begin(), model.nodes.end(),
            [](const auto& n) { return n.name == "moe_decode_gate_up"; });
        auto down = std::find_if(
            model.nodes.begin(), model.nodes.end(), [](const auto& n) {
              return n.name.find("moe_decode_down_combine") == 0;
            });
        bool pair = gate != model.nodes.end();
        ASSERT_EQ(pair, down != model.nodes.end());
        if (pair) EXPECT_EQ(gate->outputs.front(), down->inputs.front());
        const bool fold = pair && gate->outputs.size() == 5;
        if (fold) {
          EXPECT_EQ(gate->outputs[3], down->inputs[1]);
          EXPECT_EQ(gate->outputs[4], down->inputs[4]);
          ASSERT_GE(down->inputs.size(), 10u);
          EXPECT_EQ(down->inputs[8], gate->outputs[1]);
          EXPECT_EQ(down->inputs[9], gate->outputs[2]);
          EXPECT_EQ(down->outputs.front(), r.joined->id);
        } else if (pair) {
          EXPECT_EQ(gate->outputs.size(), 1u);
        }
        EXPECT_EQ(pair, enabled && (common || !block_control));
        EXPECT_EQ(fold, pair);
        pairs += pair;
        folds += fold;
      }
      RecordProperty(name + (!enabled        ? "_off"
                             : block_control ? "_control"
                                             : "_full_size"),
                     std::to_string(pairs) + "/" + std::to_string(folds));
      EXPECT_EQ(pairs, !enabled ? 0 : block_control ? 8 : 40);
      EXPECT_EQ(folds, pairs);
    }
  }
}

TEST(MoeDecodeTest, PerRowPreservesPinnedReduceSelection) {
  for (auto op : {::ml_drift::OperationType::kMean,
                  ::ml_drift::OperationType::kReduceMaximum,
                  ::ml_drift::OperationType::kReduceMinimum,
                  ::ml_drift::OperationType::kReduceProduct,
                  ::ml_drift::OperationType::kReduceSum,
                  ::ml_drift::OperationType::kAbs}) {
    SharedGraph r({2048, 512, 128, false, true}, 256, 8, true);
    r.SetRoutedScaleGroups(1, 1, 1);
    auto* dst = r.NewValue(op == ::ml_drift::OperationType::kAbs ? 2048 : 1);
    auto* tail = r.Add(::ml_drift::ToString(op), {r.joined}, {dst});
    if (op != ::ml_drift::OperationType::kAbs)
      tail->operation.attributes =
          ::ml_drift::ReduceAttributes{{::ml_drift::Axis::kChannels}};
    bool pinned_fused = false;
    for (bool reference : {true, false}) {
      ::ml_drift::GpuModel model;
      ASSERT_NO_FATAL_FAILURE(
          r.LowerShared(ModeledM4(), ::ml_drift::CalculationsPrecision::kF16,
                        reference, &model));
      const auto& last = model.nodes.back();
      bool fused = last.name.find("reduce (2 input add)") == 0;
      if (reference) {
        pinned_fused = fused;
        EXPECT_EQ(fused, op != ::ml_drift::OperationType::kAbs);
      } else {
        EXPECT_EQ(fused, pinned_fused);
        EXPECT_EQ(last.name.find("moe_decode_down_combine") == 0,
                  !pinned_fused);
        if (fused)
          EXPECT_EQ(last.inputs, (std::vector<::ml_drift::ValueId>{
                                     r.output->id, r.weighted->id}));
      }
    }
  }
}

TEST(MoeDecodeTest, SharedExpertChecksInt8Metadata) {
  for (int defect = 0; defect < 4; ++defect) {
    SharedGraph r({192, 96, 32, false, true}, 9, 3);
    if (defect == 0) r.affine[1].quantized_dimension = 1;
    if (defect == 1) r.affine[0].scale->size = 1;
    if (defect == 2) r.affine[1].zero_point->data[0] = 2;
    if (defect == 3) r.tensors[0].type = kTfLiteInt4;
    GpuModel model;
    ASSERT_NO_FATAL_FAILURE(
        r.LowerShared(ModeledM4(), CalculationsPrecision::kF16, false, &model));
    EXPECT_GT(model.nodes.size(), 4u) << defect;
  }
}

TEST(MoeDecodeTest, SharedExpertPacksInlineInt8Constants) {
  for (auto precision : ::ml_drift::GetCalculationsPrecisions()) {
    std::vector<std::vector<uint8_t>> expected;
    for (bool reference : {true, false}) {
      SharedGraph r({2048, 512, 128, false, true}, 9, 3);
      for (auto* n : r.graph.nodes()) {
        auto* a = std::any_cast<::ml_drift::FullyConnectedInt8Attributes>(
            &n->operation.attributes);
        if (!a) continue;
        const auto inputs = r.graph.FindInputs(n->id);
        const auto weight_ref = inputs[1]->tensor.ref;
        a->weights.data.resize(a->weights.shape.DimensionsProduct());
        std::mt19937 rng(9304 + weight_ref);
        for (auto& x : a->weights.data) x = static_cast<int>(rng() % 256) - 128;
        for (int i = 1; i < inputs.size(); ++i)
          ABSL_ASSERT_OK(r.graph.DeleteValue(inputs[i]->id));
      }
      ::ml_drift::GpuModel model;
      ASSERT_NO_FATAL_FAILURE(
          r.LowerShared(ModeledM4(), precision, reference, &model));
      if (!reference) ASSERT_EQ(model.nodes.size(), 2u);
      std::vector<std::vector<uint8_t>> buffers;
      for (const auto& node : model.nodes) {
        if (reference && node.name != "fully_connected_int8") continue;
        const auto& names = node.gpu_operation->GetSrcTensorsNames();
        for (int j = 0; j < names.size(); ++j) {
          if (reference
                  ? (names[j] != "weights" && names[j] != "weights_scale" &&
                     names[j] != "weights_zero_point")
                  : (names[j] != "shared_w" && names[j] != "shared_scale" &&
                     names[j] != "shared_zero_point"))
            continue;
          auto bytes = model.const_tensors.at(node.inputs[j]).GetData();
          ASSERT_FALSE(bytes.empty());
          buffers.emplace_back(bytes.begin(), bytes.end());
        }
      }
      ASSERT_EQ(buffers.size(), 6u);
      if (reference)
        expected = std::move(buffers);
      else
        EXPECT_EQ(buffers, expected);
    }
  }
}

TEST(MoeDecodeTest, SharedExpertRejectsInconsistentQuantization) {
  for (int defect = 0; defect < 6; ++defect) {
    SCOPED_TRACE(defect);
    SharedGraph r({192, 96, 32, false}, 9, 3);
    auto& down = r.quant[1];
    if (defect == 0) down.blocksize = 0;
    if (defect == 1) down.blocksize = 64;
    if (defect == 2) down.zero_point = 2;
    if (defect == 3) r.tensors[1].params.zero_point = 1;
    if (defect == 4) r.tensors[down.scale].dims->data[1] = 2;
    if (defect == 5) r.tensors[1].dims->data[1] = 64;
    GpuModel model;
    ASSERT_NO_FATAL_FAILURE(
        r.LowerShared(ModeledM4(), CalculationsPrecision::kF16, false, &model));
    EXPECT_GT(model.nodes.size(), 4u);
  }
}

TEST(MoeDecodeTest, SharedExpertChecksV2BlockShape) {
  for (int extent : {32, 16}) {
    SharedGraph r({192, 96, 32, false}, 9, 3);
    auto extents = tflite::BuildTfLiteArray({1, extent});
    TfLiteBlockwiseQuantizationV2 q{};
    q.scale = r.quant[1].scale;
    q.zero_point = kTfLiteOptionalTensor;
    q.block_shape = extents.get();
    r.tensors[1].quantization = {kTfLiteBlockwiseQuantizationV2, &q};
    auto& scale = r.tensors[q.scale];
    std::vector<uint16_t> half_scales(192 * 3, 0x3c00);
    scale.allocation_type = kTfLiteMmapRo;
    scale.data.raw_const = reinterpret_cast<const char*>(half_scales.data());
    scale.bytes = half_scales.size() * sizeof(uint16_t);
    GpuModel model;
    ASSERT_NO_FATAL_FAILURE(
        r.LowerShared(ModeledM4(), CalculationsPrecision::kF16, false, &model));
    if (extent == 32) {
      EXPECT_EQ(model.nodes.size(), 2u);
    } else {
      EXPECT_GT(model.nodes.size(), 4u);
    }
  }
}

TEST(MoeDecodeTest, SharedExpertFallback) {
  SharedGraph intact({192, 96, 32, false}, 9, 3);
  GpuModel model;
  ASSERT_NO_FATAL_FAILURE(intact.LowerShared(
      ModeledM4(), CalculationsPrecision::kF16, false, &model));
  ASSERT_EQ(model.nodes.size(), 2u);
  ASSERT_EQ(model.nodes.back().name, "moe_decode_down_combine");
  for (int form = 0; form < 6; ++form) {
    SharedGraph r({192, 96, 32, false}, 9, 3);
    if (form == 0) r.tensors[0].type = kTfLiteInt8;
    if (form == 1) r.tensors[2].type = kTfLiteFloat32;
    if (form == 2) r.graph.AddKnownGraphOutput(r.shared_hidden);
    if (form == 3) {
      r.tensors[4].type = kTfLiteFloat32;
    }
    if (form == 4) {
      auto* down = r.graph.FindProducer(r.shared_down->id);
      const auto& a =
          std::any_cast<const ::ml_drift::FullyConnectedInt4Attributes&>(
              down->operation.attributes);
      ::ml_drift::FullyConnectedInt8Attributes i8;
      i8.weights.shape =
          std::get<
              ::ml_drift::Tensor<::ml_drift::OHWI, SharedGraph::Type::kInt4>>(
              a.weights)
              .shape;
      i8.scale.shape = a.scale.shape;
      r.graph.FindInputs(down->id)[1]->tensor.shape.c *= 2;
      r.tensors[1].type = kTfLiteInt8;
      down->operation.type = ToString(SharedGraph::Op::kFullyConnectedInt8);
      down->operation.attributes = std::move(i8);
    }
    if (form == 5) {
      auto* copy = r.NewValue(192);
      r.Add(ToString(SharedGraph::Op::kAbs), {r.shared_down}, {copy});
    }
    GpuModel model;
    ASSERT_NO_FATAL_FAILURE(
        r.LowerShared(ModeledM4(), CalculationsPrecision::kF16, false, &model));
    EXPECT_GT(model.nodes.size(), 4);
  }
}

}  // namespace
}  // namespace litert::ml_drift::testing

#ifndef MOE_EXECUTE_METAL
namespace litert::ml_drift::testing {
namespace {
// Compile the positional aggregate as a caller targeting the previous header.
TEST(MoeDecodeTest, LegacyPartitionOnlyInitializer) {
  MlDriftDelegateOptions options{
      {},  // precision
      {},  // debug_delegate_partition
      {},  // debug_first_delegate_node_index
      {},  // debug_last_delegate_node_index
      {},  // enable_constant_tensors_sharing
      {},  // enable_fast_tuning
      {},  // enable_op_profiling
      {},  // enable_op_profiling_detailed_report
      {},  // enable_infinite_float_capping
      {},  // serialization_dir
      {},  // model_token
      {},  // program_cache_fd
      {},  // weight_cache_fd
      {},  // serialize_program_cache
      {},  // serialize_external_tensors
      {},  // prefer_texture_weights
      {},  // has_prepacked_external_tflite_tensors
      {},  // allow_src_quantized_fc_conv_ops
      {},  // hint_waiting_for_completion
      {},  // litert_benchmark_mode
      {},  // litert_external_tensors_mode
      {},  // litert_external_tensor_patterns
      {},  // use_buffer_storage_type
      {},  // litert_buffer_storage_tensor_patterns
      {},  // madvise_original_shared_tensors
      {},  // gpu_priority
      {},  // weight_loader
      {},  // custom_op_registry
      {},  // wait_type
      {},  // convert_weights_on_gpu
      {},  // wait_for_weights_conversion_complete
      {},  // cache_compiled_programs_only
      {},  // num_steps_of_command_buffer_preparations
#ifdef __EMSCRIPTEN__
      {},  // webGpuDevice
      {},  // webGpuAdapterInfo
#endif
      {},  // allocate_gpu_memory_for_io_tensors
      {},  // preferred_device_substr
      {},  // hint_fully_delegated_to_single_delegate
      {},  // num_threads_to_upload
      {},  // num_threads_to_compile
      {},  // disable_shader_optimization
#ifdef __APPLE__
      {},  // use_metal_argument_buffers
      {},  // enable_metal_residency_set
#endif
      {},    // runtime_context
      {},    // kernel_batch_size
      {},    // shared_tensor_maps_from_client
      {},    // use_f32_accum_for_fp16
      {},    // use_ir_model
      {},    // enable_qkv_norm_rope_fusion
      {},    // enable_short_conv_step_fusion
      {},    // enable_host_ptr_io_buffers
      {},    // force_host_ptr_io_buffers
      true,  // partition_only
  };
  EXPECT_FALSE(options.enable_host_ptr_io_buffers);
  EXPECT_FALSE(options.force_host_ptr_io_buffers);
  EXPECT_TRUE(options.partition_only);
  EXPECT_TRUE(options.enable_moe_decode_fusion);
}

TEST(MoeDecodeTest, NonMoePartitionHitsMainKeyBeforeLowering) {
  MlDriftDelegateData data{};
  data.options = std::make_unique<MlDriftDelegateOptions>();
  data.options->convert_weights_on_gpu = false;
  data.options->serialize_program_cache = true;
  data.options->cache_compiled_programs_only = false;
  data.model_token = absl::StrCat("no-moe-", std::random_device()());
  data.serialization_dir = ::testing::TempDir();
  absl::Cleanup remove_cache = [&] {
    std::remove((data.serialization_dir + "/" + data.model_token +
                 "_mldrift_program_cache.bin")
                    .c_str());
  };
  TfLiteContext context{};
  ::ml_drift::CreateGpuModelInfo info{};
  info.storage_type = ::ml_drift::TensorStorageType::kBuffer;
  info.precision = ::ml_drift::CalculationsPrecision::kF32;
  // Neither frontend can lower this test operation. A hit must reach restore
  // without asking a selector to create a GPU operation.
  ::ml_drift::GraphFloat32 graph;
  auto* op = graph.NewNode();
  op->operation.type = "no_lowerer";
  auto* input = graph.NewValue();
  input->tensor.type = ::ml_drift::DataType::kFloat32;
  input->tensor.shape = ::ml_drift::BHWC(1, 1, 1, 4);
  auto* output = graph.NewValue();
  output->tensor = input->tensor;
  graph.AddConsumer(op->id, input->id);
  graph.SetProducer(op->id, output->id);
  ::ml_drift::ir::IrModel model;
  auto* ir_op = model.add_op();
  ir_op->name = "no_lowerer";
  auto src = model.add_tensor(input->tensor.type, input->tensor.shape)->id;
  auto dst = model.add_tensor(output->tensor.type, output->tensor.shape)->id;
  model.AddConsumer(src, ir_op->id);
  model.SetProducer(dst, ir_op->id);
  model.add_input(src);
  model.add_output(dst);
  for (auto api : {::ml_drift::GpuApi::kOpenCl, ::ml_drift::GpuApi::kWebGpu,
                   ::ml_drift::GpuApi::kMetal}) {
    auto gpu = ModeledM4();
    gpu.gpu_api = api;
    CacheTestBackend backend(gpu);
    DelegateKernelTestPeer kernel(&data, &backend);
    for (bool ir : {false, true}) {
      data.options->use_ir_model = ir;
      const auto key = tflite::delegates::Serialization::GetFingerprint(
          data.model_token, kernel.ComputeOptionsFingerprint(), &context,
          nullptr);
      {
        ::ml_drift::SerializationProgramCache cache(data.serialization_dir,
                                                    data.model_token);
        ABSL_ASSERT_OK(cache.Insert(key, "main entry"));
      }
      ABSL_EXPECT_OK(
          ir ? kernel.InitInferenceContext(&context, nullptr, info, &model)
             : kernel.InitInferenceContext(&context, nullptr, info, &graph));
    }
    EXPECT_EQ(backend.restores, 2);
    EXPECT_EQ(backend.fresh, 0);
    EXPECT_EQ(backend.info_reads, 2);
  }
}

template <typename Initialize>
void ExpectSuccessfulCandidateInit(Initialize initialize) {
#ifdef ML_DRIFT_MEM_STATS
  ::testing::internal::CaptureStdout();
#endif
  const auto status = initialize();
#ifdef ML_DRIFT_MEM_STATS
  const auto log = ::testing::internal::GetCapturedStdout();
  const std::string record = "Loading: inference context init";
  const auto pos = log.find(record);
  ASSERT_NE(pos, std::string::npos);
  EXPECT_EQ(log.find(record, pos + record.size()), std::string::npos);
  EXPECT_NE(log.find("latency:", pos), std::string::npos);
  EXPECT_NE(log.find("peak alloc:", pos), std::string::npos);
#endif
  ABSL_ASSERT_OK(status);
}

TEST(MoeDecodeTest, SelectedDecodeAlwaysCreatesFreshPipeline) {
  CacheTestBackend backend(ModeledM4());
  backend.expect_fold = true;
  MlDriftDelegateData data{};
  data.options = std::make_unique<MlDriftDelegateOptions>();
  data.options->enable_moe_decode_fusion = true;
  data.options->convert_weights_on_gpu = false;
  data.options->serialize_program_cache = true;
  data.options->cache_compiled_programs_only = false;
  data.model_token = absl::StrCat("decode-restore-", std::random_device()());
  data.serialization_dir = ::testing::TempDir();
  absl::Cleanup remove_cache = [&] {
    std::remove((data.serialization_dir + "/" + data.model_token +
                 "_mldrift_program_cache.bin")
                    .c_str());
  };
  DelegateKernelTestPeer kernel(&data, &backend);
  ::ml_drift::CreateGpuModelInfo info{};
  info.storage_type = ::ml_drift::TensorStorageType::kBuffer;
  info.precision = ::ml_drift::CalculationsPrecision::kF32;
  for (int load = 0; load < 2; ++load) {
    SharedGraph layer({192, 96, 32, false}, 9, 3);
    ASSERT_NO_FATAL_FAILURE(layer.PreparePrivateWeights());
    auto* sink = layer.NewValue(192);
    layer
        .Add(ToString(::ml_drift::OperationType::kSoftmax), {layer.joined},
             {sink})
        ->operation.attributes =
        ::ml_drift::SoftmaxAttributes{::ml_drift::Axis::kChannels};
    ASSERT_NO_FATAL_FAILURE(ExpectSuccessfulCandidateInit([&] {
      return kernel.InitInferenceContext(&layer.context, nullptr, info,
                                         &layer.graph);
    }));
  }
  EXPECT_EQ(backend.fresh, 2);
  EXPECT_EQ(backend.restores, 0);
}

// At selector entry the cache is already specialized and the shared manager
// supplies converted weight descriptors. Keep the bound cache write before
// the router, where it is outside the private-write interval.
TEST(MoeDecodeTest, Qwen4DecodeWithSharedGpuWeightsAndCappedRouter) {
  CacheTestBackend backend(ModeledM4());
  backend.expect_fold = true;
  MlDriftDelegateData data{};
  data.options = std::make_unique<MlDriftDelegateOptions>();
  data.options->enable_moe_decode_fusion = true;
  auto& options = *data.options;
  options.enable_constant_tensors_sharing = true;
  options.convert_weights_on_gpu = true;
  options.enable_infinite_float_capping = true;
  options.hint_fully_delegated_to_single_delegate = true;
  options.litert_external_tensor_patterns = {
      "kv_cache_", "logits", "param_tensor", "w_prime", "lora_"};
  options.litert_buffer_storage_tensor_patterns = {
      "kv_cache_c_", "kv_cache_r_", "kv_cache_",
      "w_prime",     "lora_",       "param_tensor"};
  SharedGraph layer({2048, 512, 128, true, true}, 256, 8, true, false,
                    options.enable_infinite_float_capping);
  ::ml_drift::CreateGpuModelInfo info{};
  info.precision = CalculationsPrecision::kF16;
  info.storage_type = ::ml_drift::TensorStorageType::kBuffer;
  std::vector<ManagerTensor> weights;
  layer.BindWeightDescriptors(info, options.enable_constant_tensors_sharing,
                              weights);

  const auto shape = BHWC(1, 2, 4 * 512, 256);
  auto* cache_input = layer.NewValue(256);
  auto* cache_output = layer.NewValue(256);
  cache_input->tensor.shape = cache_output->tensor.shape = shape;
  ::ml_drift::Node* copy;
  ABSL_ASSERT_OK(
      layer.graph.InsertNodeAfter(layer.graph.nodes().front()->id, &copy));
  copy->operation.type = ToString(SharedGraph::Op::kCopy);
  layer.graph.AddConsumer(copy->id, cache_input->id);
  layer.graph.SetProducer(copy->id, cache_output->id);
  auto* sink = layer.NewValue(2048);
  layer.Add(ToString(SharedGraph::Op::kSoftmax), {layer.joined}, {sink})
      ->operation.attributes =
      ::ml_drift::SoftmaxAttributes{::ml_drift::Axis::kChannels};
  // kv_cache_k_3 on this decoder matches the external and buffer patterns.
  for (const auto* patterns :
       {&options.litert_external_tensor_patterns,
        &options.litert_buffer_storage_tensor_patterns}) {
    ASSERT_TRUE(std::any_of(
        patterns->begin(), patterns->end(), [](const auto& pattern) {
          return std::string_view("kv_cache_k_3").find(pattern) !=
                 std::string_view::npos;
        }));
  }
  ::ml_drift::TensorDescriptor cache(::ml_drift::DataType::kFloat16,
                                     info.storage_type,
                                     ::ml_drift::Layout::kHWC);
  cache.SetBHWCShape(shape);
  for (const auto* v : {cache_input, cache_output})
    info.external_mutable_tensors[v->id] = cache;
  DelegateKernelTestPeer kernel(&data, &backend);
  kernel.SetSharedConstantIds(layer.constants);
  ABSL_ASSERT_OK(
      kernel.InitInferenceContext(&layer.context, nullptr, info, &layer.graph));
  EXPECT_EQ(backend.fresh, 1);
}

TEST(MoeDecodeTest, LinkedTailBufferBudget) {
  auto gpu = ModeledM4();
  gpu.metal_info.image2d_max_width = gpu.metal_info.image2d_max_height = 16384;
  for (const auto& [adds, argument_buffer] :
       {std::pair{18, false}, {19, false}, {22, false}, {22, true}}) {
    SCOPED_TRACE(::testing::Message()
                 << adds << " adds, argument buffer " << argument_buffer);
    SharedGraph layer({192, 96, 32, true, true}, 16, 4, true, false, true);
    auto* edge = layer.joined;
    for (int i = 0; i < adds; ++i) {
      auto* next = layer.NewValue(192);
      layer.Add(ToString(SharedGraph::Op::kAdd), {edge, layer.NewValue(192)},
                {next});
      edge = next;
    }
    layer
        .Add(ToString(SharedGraph::Op::kSoftmax), {edge}, {layer.NewValue(192)})
        ->operation.attributes =
        ::ml_drift::SoftmaxAttributes{::ml_drift::Axis::kChannels};
    ::ml_drift::CreateGpuModelInfo info{};
    info.storage_type = ::ml_drift::TensorStorageType::kBuffer;
    info.precision = CalculationsPrecision::kF16;
    info.hints.use_metal_argument_buffers = argument_buffer;
    std::vector<ManagerTensor> manager;
    layer.BindWeightDescriptors(info, true, manager);
    CacheTestBackend backend(gpu);
    // The completed down kernel has 12 + adds buffers and one uniforms buffer.
    backend.expect_decode = backend.expect_fold = adds == 18 || argument_buffer;
    MlDriftDelegateData data{};
    data.options = std::make_unique<MlDriftDelegateOptions>();
    data.options->enable_moe_decode_fusion = true;
    data.options->enable_constant_tensors_sharing = true;
    DelegateKernelTestPeer kernel(&data, &backend);
    kernel.SetSharedConstantIds(layer.constants);
    ABSL_ASSERT_OK(kernel.InitInferenceContext(&layer.context, nullptr, info,
                                               &layer.graph));
    EXPECT_EQ(backend.fresh, 1);
  }
}

TEST(MoeDecodeTest, PipelineLimitRetriesWithStockProgram) {
  for (bool fold : {false, true}) {
    CacheTestBackend backend(ModeledM4());
    backend.expect_fold = fold;
    backend.pipeline_limit = 1;
    MlDriftDelegateData data{};
    data.options = std::make_unique<MlDriftDelegateOptions>();
    data.options->enable_moe_decode_fusion = true;
    data.options->enable_constant_tensors_sharing = true;
    data.options->convert_weights_on_gpu = true;
    DelegateKernelTestPeer kernel(&data, &backend);
    ::ml_drift::CreateGpuModelInfo info{};
    info.storage_type = ::ml_drift::TensorStorageType::kBuffer;
    info.precision = CalculationsPrecision::kF32;
    SharedGraph layer({192, 96, 32, false}, 9, 3);
    ASSERT_NO_FATAL_FAILURE(layer.PreparePrivateWeights());
    // Tapping the dot keeps its ordinary branch and selects routed decode
    // alone.
    if (!fold) layer.graph.AddKnownGraphOutput(layer.dot);
    auto* sink = layer.NewValue(192);
    layer
        .Add(ToString(::ml_drift::OperationType::kSoftmax), {layer.joined},
             {sink})
        ->operation.attributes =
        ::ml_drift::SoftmaxAttributes{::ml_drift::Axis::kChannels};
    auto* table = layer.NewValue(192);
    TensorFloat32 constant;
    constant.shape = table->tensor.shape;
    constant.data.assign(192, 0.25f);
    layer.Add(ToString(SharedGraph::Op::kConstant), {}, {table})
        ->operation.attributes = ::ml_drift::ConstTensorAttributes{constant};
    auto* output = layer.NewValue(192);
    layer.Add(ToString(SharedGraph::Op::kAdd), {sink, table}, {output});
    ABSL_ASSERT_OK(kernel.InitInferenceContext(&layer.context, nullptr, info,
                                               &layer.graph));
    EXPECT_EQ(backend.fresh, 2);
    EXPECT_EQ(backend.restores, 0);
    EXPECT_TRUE(backend.outputs.count(output->id));
    ExpectStockProgram(layer, ModeledM4(), info, backend.program);
  }
}

::ml_drift::ir::IrTensorId AddRoutedIrOp(SharedGraph& layer,
                                         ::ml_drift::ir::IrModel& model) {
  auto* moe = model.add_op();
  moe->name = kMoeExpertsType;
  ir::MoeExpertsAttributes attr;
  attr.weight_type = ir::MoeExpertsAttributes::WeightType::kInt4;
  const auto& weights = std::any_cast<const MoeExpertsAttributes&>(
      layer.moe->operation.attributes);
  attr.model_dim = weights.model_dim;
  attr.hidden_dim = weights.hidden_dim;
  attr.num_experts = weights.num_experts;
  attr.num_active_experts = weights.num_active_experts;
  attr.ff_gate_scale = weights.ff_gate_scale;
  attr.ff1_scale = weights.ff1_scale;
  attr.linear_scale = weights.linear_scale;
  moe->attr = std::move(attr);
  for (const auto* v : layer.graph.FindInputs(layer.moe->id)) {
    auto id = model.add_tensor(v->tensor.type, v->tensor.shape)->id;
    model.add_input(id);
    model.AddConsumer(id, moe->id);
  }
  auto result =
      model.add_tensor(layer.output->tensor.type, layer.output->tensor.shape)
          ->id;
  model.SetProducer(result, moe->id);
  return result;
}

TEST(MoeDecodeTest, RoutedIrLinkedTailBufferBudget) {
  const auto gpu = ModeledM4();
  ASSERT_EQ(gpu.GetMaxBufferArguments(), 31);
  for (bool enabled : {false, true}) {
    for (int adds : {23, 24}) {
      SCOPED_TRACE(::testing::Message()
                   << "fusion=" << enabled << " adds=" << adds);
      SharedGraph layer({192, 96, 32, false}, 9, 3);
      ASSERT_NO_FATAL_FAILURE(layer.PreparePrivateWeights());
      ::ml_drift::ir::IrModel model;
      auto edge = AddRoutedIrOp(layer, model);
      auto tensor = [&] {
        const auto& output = layer.output->tensor;
        return model.add_tensor(output.type, output.shape)->id;
      };
      auto append = [&](SharedGraph::Op type) {
        auto* op = model.add_op();
        op->name = ToString(type);
        model.AddConsumer(edge, op->id);
        edge = tensor();
        model.SetProducer(edge, op->id);
        return op;
      };
      for (int i = 0; i < adds; ++i) {
        auto* add = append(SharedGraph::Op::kAdd);
        auto side = tensor();
        model.add_input(side);
        model.AddConsumer(side, add->id);
      }
      append(SharedGraph::Op::kSoftmax)->attr =
          ::ml_drift::SoftmaxAttributes{::ml_drift::Axis::kChannels};
      model.add_output(edge);

      MlDriftDelegateData data{};
      data.options = std::make_unique<MlDriftDelegateOptions>();
      data.options->enable_moe_decode_fusion = enabled;
      data.options->use_ir_model = true;
      data.options->convert_weights_on_gpu = false;
      ::ml_drift::CreateGpuModelInfo info{};
      info.precision = CalculationsPrecision::kF32;
      info.storage_type = ::ml_drift::TensorStorageType::kBuffer;
      // The routed tail needs 7 + adds data buffers and one uniforms buffer.
      // Stock needs two fewer slots and fits at both lengths.
      CacheTestBackend backend(gpu);
      backend.expect_decode = enabled && adds == 23;
      DelegateKernelTestPeer kernel(&data, &backend);
      ABSL_ASSERT_OK(
          kernel.InitInferenceContext(&layer.context, nullptr, info, &model));
      EXPECT_EQ(backend.fresh, 1);
    }
  }
}

void CheckDecodeFusionOption(const ::ml_drift::GpuInfo& gpu,
                             bool expect_selection) {
  for (bool use_ir : {false, true}) {
    SCOPED_TRACE(use_ir ? "IR" : "GraphFloat32");
    SharedGraph layer({192, 96, 32, false}, 9, 3);
    ASSERT_NO_FATAL_FAILURE(layer.PreparePrivateWeights());
    const auto softmax =
        ::ml_drift::SoftmaxAttributes{::ml_drift::Axis::kChannels};
    layer
        .Add(ToString(SharedGraph::Op::kSoftmax), {layer.joined},
             {layer.NewValue(192)})
        ->operation.attributes = softmax;
    ::ml_drift::ir::IrModel ir_model;
    auto result = AddRoutedIrOp(layer, ir_model);
    auto* reader = ir_model.add_op();
    reader->name = ToString(SharedGraph::Op::kSoftmax);
    reader->attr = softmax;
    auto sink =
        ir_model
            .add_tensor(layer.output->tensor.type, layer.output->tensor.shape)
            ->id;
    ir_model.AddConsumer(result, reader->id);
    ir_model.SetProducer(sink, reader->id);
    ir_model.add_output(sink);

    MlDriftDelegateData data{};
    data.options = std::make_unique<MlDriftDelegateOptions>();
    ASSERT_TRUE(data.options->enable_moe_decode_fusion);
    data.options->use_ir_model = use_ir;
    data.options->convert_weights_on_gpu = false;
    data.options->serialize_program_cache = true;
    data.options->cache_compiled_programs_only = false;
    data.model_token = absl::StrCat("decode-option-", std::random_device()());
    data.serialization_dir = ::testing::TempDir();
    const std::string file = data.serialization_dir + "/" + data.model_token +
                             "_mldrift_program_cache.bin";
    absl::Cleanup cleanup = [&] { std::remove(file.c_str()); };
    CacheTestBackend backend(gpu);
    ::ml_drift::CreateGpuModelInfo info{};
    info.storage_type = ::ml_drift::TensorStorageType::kBuffer;
    info.precision = CalculationsPrecision::kF32;
    // The disabled cold open writes under the ordinary key. A selected open
    // must bypass that entry. The next disabled open must restore it.
    for (bool enabled : {false, true, false}) {
      data.options->enable_moe_decode_fusion = enabled;
      backend.expect_decode = enabled && expect_selection;
      backend.expect_fold = backend.expect_decode && !use_ir;
      backend.expect_serialized = !backend.expect_decode;
      DelegateKernelTestPeer kernel(&data, &backend);
      ABSL_ASSERT_OK(use_ir ? kernel.InitInferenceContext(
                                  &layer.context, nullptr, info, &ir_model)
                            : kernel.InitInferenceContext(
                                  &layer.context, nullptr, info, &layer.graph));
      if (enabled || backend.restores) continue;
      ::ml_drift::SerializationProgramCache cache(data.serialization_dir,
                                                  data.model_token);
      const auto key = tflite::delegates::Serialization::GetFingerprint(
          data.model_token, kernel.ComputeOptionsFingerprint(), &layer.context,
          nullptr);
      ABSL_ASSERT_OK(cache.LookUpHandle(key).status());
      if (use_ir) {
        ir::LiteRtOpSelector stock(&info, &gpu);
        GpuModel reference;
        ABSL_ASSERT_OK(::ml_drift::ir::IrModelToGpuModel(ir_model, info, gpu,
                                                         &reference, &stock));
        ExpectSameProgram(reference, backend.program);
      } else {
        ExpectStockProgram(layer, gpu, info, backend.program);
      }
    }
    EXPECT_EQ(backend.selected_contexts, expect_selection ? 1 : 0);
    EXPECT_EQ(backend.fresh, expect_selection ? 2 : 1);
    EXPECT_EQ(backend.restores, expect_selection ? 1 : 2);
  }
}

TEST(MoeDecodeTest, DecodeFusionOptionControlsProgramManagerAndCache) {
  CheckDecodeFusionOption(ModeledM4(), /*expect_selection=*/true);
}

TEST(MoeDecodeTest, ASeriesMetalUsesOrdinaryProgramManagerAndCache) {
  auto gpu = ModeledM4();
  ::ml_drift::GetGpuInfoFromDeviceDescription("Apple A17 Pro",
                                              ::ml_drift::GpuApi::kMetal, &gpu);
  CheckDecodeFusionOption(gpu, /*expect_selection=*/false);
}

TEST(MoeDecodeTest, OffMetalDecodeUsesOrdinaryProgramManagerAndCache) {
  for (auto api : {::ml_drift::GpuApi::kOpenCl, ::ml_drift::GpuApi::kWebGpu}) {
    SCOPED_TRACE(api == ::ml_drift::GpuApi::kOpenCl ? "OpenCL" : "WebGPU");
    CheckDecodeFusionOption(ModeledAdreno(api), /*expect_selection=*/false);
  }
}

TEST(MoeDecodeTest, RefusedCandidateUsesCurrentOutputList) {
  MlDriftDelegateData data{};
  data.options = std::make_unique<MlDriftDelegateOptions>();
  data.options->convert_weights_on_gpu = false;
  data.options->serialize_program_cache = true;
  data.options->cache_compiled_programs_only = false;
  data.model_token = absl::StrCat("candidate-taps-", std::random_device()());
  data.serialization_dir = ::testing::TempDir();
  const std::string file = data.serialization_dir + "/" + data.model_token +
                           "_mldrift_program_cache.bin";
  absl::Cleanup cleanup = [&] { std::remove(file.c_str()); };
  CacheTestBackend backend(ModeledM4());
  backend.expect_decode = false;
  backend.expect_serialized = true;
  DelegateKernelTestPeer kernel(&data, &backend);
  ::ml_drift::CreateGpuModelInfo info{};
  info.storage_type = ::ml_drift::TensorStorageType::kBuffer;
  info.precision = ::ml_drift::CalculationsPrecision::kF32;
  for (bool expose_a : {false, true, true}) {
    ::ml_drift::ir::IrModel model;
    using Op = ::ml_drift::OperationType;
    auto tensor = [&](int width) {
      return model
          .add_tensor(::ml_drift::DataType::kFloat32,
                      ::ml_drift::BHWC(1, 1, 1, width))
          ->id;
    };
    auto append = [&](Op type, auto input, auto output) {
      auto* op = model.add_op();
      op->name = ::ml_drift::ToString(type);
      model.AddConsumer(input, op->id);
      model.SetProducer(output, op->id);
      return op;
    };
    SharedGraph layer({32, 32, 16, false}, 2, 1);
    auto result = AddRoutedIrOp(layer, model);
    auto branch = tensor(32);
    append(Op::kAbs, result, branch);
    model.add_output(branch);
    auto u = tensor(16384);
    model.add_input(u);
    auto a = tensor(16384);
    auto b = tensor(16384);
    auto bind = [&](auto id) {
      info.external_mutable_tensors[id] = ::ml_drift::TensorDescriptor(
          ::ml_drift::DataType::kFloat32,
          ::ml_drift::TensorStorageType::kBuffer, ::ml_drift::Layout::kHWC);
    };
    bind(u);
    bind(branch);
    for (auto tap : {a, b}) {
      append(tap == a ? Op::kAbs : Op::kNeg, u, tap);
      auto sum = tensor(1);
      append(Op::kReduceSum, tap, sum)->attr =
          ::ml_drift::ReduceAttributes{{::ml_drift::Axis::kChannels}};
      model.add_output(sum);
      bind(sum);
    }
    model.add_output(expose_a ? a : b);
    backend.outputs.clear();
    ASSERT_NO_FATAL_FAILURE(ExpectSuccessfulCandidateInit([&] {
      return kernel.InitInferenceContext(&layer.context, nullptr, info, &model);
    }));
    EXPECT_TRUE(backend.outputs.count(expose_a ? a : b));
    EXPECT_FALSE(backend.outputs.count(expose_a ? b : a));
  }
  EXPECT_EQ(backend.fresh, 2);
  EXPECT_EQ(backend.restores, 1);
}
}  // namespace
}  // namespace litert::ml_drift::testing
#endif  // !MOE_EXECUTE_METAL
