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

#include "ml_drift_delegate/delegate/composite/moe_shared_expert.h"

#include <algorithm>
#include <any>
#include <cstddef>
#include <limits>
#include <utility>
#include <variant>

#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_replace.h"  // from @com_google_absl
#include "ml_drift/common/kernels/fully_connected.h"  // from @ml_drift
#include "ml_drift/common/kernels/fully_connected_util.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/task/buffer_desc.h"  // from @ml_drift
#include "ml_drift/common/task/weights_conversion.h"  // from @ml_drift
#include "ml_drift/common/util.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/glu_parser.h"
#include "ml_drift_delegate/delegate/composite/moe_experts_kernel.h"
#include "ml_drift_delegate/delegate/composite/moe_experts_parser.h"
#include "ml_drift_delegate/tflite/model_builder_helper.h"

namespace litert::ml_drift {
namespace {
using Op = ::ml_drift::OperationType;
using Handle = ::ml_drift::GpuModelBuilder::TensorHandle;
using Precision = ::ml_drift::CalculationsPrecision;

// Check the original model metadata before using the possibly promoted scales.
bool HasSymmetricHalfBlockScales(int64_t ref, const TfLiteContext& context,
                                 int block, const ::ml_drift::OHWI& shape) {
  if (!context.tensors || ref < 0 || ref >= context.tensors_size) return false;
  const auto& t = context.tensors[ref];
  if (t.type != kTfLiteInt4 || !t.quantization.params || t.is_variable ||
      t.params.zero_point != 0)
    return false;
  int scale;
  if (t.quantization.type == kTfLiteBlockwiseQuantization) {
    const auto* q =
        static_cast<const TfLiteBlockwiseQuantization*>(t.quantization.params);
    if (q->blocksize != block || q->zero_point != kTfLiteOptionalTensor ||
        q->quantized_dimension != 0)
      return false;
    scale = q->scale;
    if (block <= 0 || shape.i % block || scale < 0 ||
        scale >= context.tensors_size)
      return false;
    auto matrix = [](const TfLiteIntArray* dims, int rows, int columns) {
      return dims && dims->size == 2 && dims->data[0] == rows &&
             dims->data[1] == columns;
    };
    if (!matrix(t.dims, shape.o, shape.i) ||
        !matrix(context.tensors[scale].dims, shape.o, shape.i / block))
      return false;
  } else if (t.quantization.type == kTfLiteBlockwiseQuantizationV2) {
    const auto* q = static_cast<const TfLiteBlockwiseQuantizationV2*>(
        t.quantization.params);
    // V2 carries the actual extents in block_shape. The legacy blocksize
    // field is ignored by the parser when this array is present.
    if (q->zero_point != kTfLiteOptionalTensor) return false;
    auto params =
        GetBlockwiseV2Params(context.tensors, context.tensors_size, t);
    BlockwiseV2WeightsInfo info;
    if (!params.ok() || !GetBlockwiseV2WeightsInfo(t, *params, &info).ok() ||
        info.weights_shape != shape ||
        info.scale_shape != ::ml_drift::OHWI(shape.o, 1, 1, shape.i / block))
      return false;
    const int rank = t.dims->size;
    const int input_axis = rank == 2 ? 1 : rank - 2;
    if (q->block_shape->data[input_axis] != block) return false;
    scale = q->scale;
  } else {
    return false;
  }
  return scale >= 0 && scale < context.tensors_size &&
         !context.tensors[scale].is_variable &&
         context.tensors[scale].type == kTfLiteFloat16;
}

// Match the parser's affine INT8 form, including deduplicated zero points.
bool HasChannelQuantization(int64_t ref, const TfLiteContext& context,
                            const ::ml_drift::FullyConnectedInt8Attributes& a) {
  if (!context.tensors || ref < 0 || ref >= context.tensors_size) return false;
  const auto& t = context.tensors[ref];
  const auto& shape = a.weights.shape;
  if (t.type != kTfLiteInt8 || t.is_variable || !t.dims || t.dims->size != 2 ||
      t.dims->data[0] != shape.o || t.dims->data[1] != shape.i ||
      t.quantization.type != kTfLiteAffineQuantization)
    return false;
  const auto* q =
      static_cast<const TfLiteAffineQuantization*>(t.quantization.params);
  if (!q || q->quantized_dimension != 0 || !q->scale ||
      q->scale->size != shape.o || a.scale.size() != shape.o ||
      a.zero_point.size() != shape.o)
    return false;
  int count = q->zero_point ? q->zero_point->size : 0;
  if (count != 0 && count != 1 && count != shape.o) return false;
  for (int o = 0; o < shape.o; ++o) {
    const int zp = count ? q->zero_point->data[count == 1 ? 0 : o] : 0;
    if (zp < -128 || zp > 127 || a.zero_point.Data()[o] != zp ||
        a.scale.Data()[o] != q->scale->data[o])
      return false;
  }
  return true;
}

std::optional<SharedProjection> Int8Projection(
    const ::ml_drift::GraphFloat32& graph, const ::ml_drift::Node& fc,
    const ::ml_drift::OHWI& shape, const TfLiteContext& context,
    ::ml_drift::GpuModelBuilder* b, int inline_ref) {
  const auto* a = std::any_cast<::ml_drift::FullyConnectedInt8Attributes>(
      &fc.operation.attributes);
  auto inputs = graph.FindInputs(fc.id);
  const bool inlined = inputs.size() == 1;
  const ::ml_drift::OHWI params(shape.o, 1, 1, 1);
  const int64_t bytes = static_cast<int64_t>(shape.i) * shape.o;
  if (!a || (!inlined && inputs.size() != 4) || !a->bias.empty() ||
      a->weights.shape != shape || a->scale.shape != params ||
      a->zero_point.shape != params ||
      bytes > std::numeric_limits<int>::max() ||
      !HasChannelQuantization(inlined ? inline_ref : inputs[1]->tensor.ref,
                              context, *a))
    return std::nullopt;
  auto src = b->GetTensor(inputs[0]->id);
  auto dst = b->GetTensor(graph.FindOutputs(fc.id)[0]->id);
  if (!src.ok() || !dst.ok()) return std::nullopt;
  const auto dtype = src->tensor_desc.GetDataType();
  const auto precision = b->GetConvPrecision(dtype);
  auto out_shape = dst->tensor_desc.GetBHWCShape();
  const auto desc = b->GetFullyConnectedInt8WeightsDesc(shape);
  if (desc.layout != ::ml_drift::WeightsLayout::kOSpatialIOGroupI4O4 ||
      !::ml_drift::IsFullyConnectedRecommended(b->gpu_info(), precision, shape,
                                               out_shape))
    return std::nullopt;
  Handle weights{}, scale{}, zp{};
  if (inlined) {
    if (a->weights.size() < bytes) return std::nullopt;
    scale.tensor_desc = ::ml_drift::TensorDescriptor(
        dtype, ::ml_drift::TensorStorageType::kBuffer,
        ::ml_drift::Layout::kLinear);
    zp.tensor_desc = scale.tensor_desc;
  } else {
    auto w = b->GetTensor(inputs[1]->id), sc = b->GetTensor(inputs[2]->id),
         z = b->GetTensor(inputs[3]->id);
    auto linear = [&](const ::ml_drift::TensorDescriptor& td) {
      return td.GetDataType() == dtype &&
             td.GetLayout() == ::ml_drift::Layout::kLinear &&
             td.GetBHWCShape() == ::ml_drift::BHWC(1, 1, 1, shape.o);
    };
    if (!w.ok() || !sc.ok() || !z.ok() ||
        w->tensor_desc.GetDataType() != ::ml_drift::DataType::kUint8 ||
        w->tensor_desc.GetStorageType() !=
            ::ml_drift::TensorStorageType::kBuffer ||
        w->tensor_desc.GetBHWCShape() != ::ml_drift::BHWC(1, 1, 1, bytes) ||
        !linear(sc->tensor_desc) || !linear(z->tensor_desc))
      return std::nullopt;
    weights = *w;
    scale = *sc;
    zp = *z;
  }
  ::ml_drift::ExternalWeights ext;
  ext.shape = shape;
  ext.desc = desc;
  ext.scale = &scale.tensor_desc;
  ext.zero_point = &zp.tensor_desc;
  ext.scale_zp_shape = params;
  auto kernel = ::ml_drift::CreateFullyConnectedExternalWeights(
      b->gpu_info(), precision, src->tensor_desc, dst->tensor_desc, ext,
      nullptr, &out_shape);
  if (!kernel.ok()) return std::nullopt;
  return SharedProjection{weights, scale, shape, kernel->work_group_size_.y,
                          zp};
}

std::optional<SharedProjection> Projection(
    const ::ml_drift::GraphFloat32& graph, const ::ml_drift::Node& fc,
    int input, int output, int block, const TfLiteContext& context,
    ::ml_drift::GpuModelBuilder* b, int inline_ref) {
  if (fc.operation.type == ::ml_drift::ToString(Op::kFullyConnectedInt8))
    return Int8Projection(graph, fc, ::ml_drift::OHWI(output, 1, 1, input),
                          context, b, inline_ref);
  auto a = std::any_cast<::ml_drift::FullyConnectedInt4Attributes>(
      &fc.operation.attributes);
  const ::ml_drift::OHWI shape(output, 1, 1, input);
  auto inputs = graph.FindInputs(fc.id);
  if (!a || (inputs.size() != 3 && inputs.size() != 1) || !a->bias.empty() ||
      a->zero_point.shape.o != 0 || !a->zero_point.empty() ||
      a->scale.shape != ::ml_drift::OHWI(output, 1, 1, input / block) ||
      std::visit([](const auto& w) { return w.shape; }, a->weights) != shape)
    return std::nullopt;
  auto src = b->GetTensor(inputs[0]->id);
  auto dst = b->GetTensor(graph.FindOutputs(fc.id)[0]->id);
  if (!src.ok() || !dst.ok()) return std::nullopt;
  const auto desc = b->GetFullyConnectedInt4WeightsDesc(shape);
  const int64_t bytes = static_cast<int64_t>(input) * output / 2;
  if (desc.layout != ::ml_drift::WeightsLayout::kOSpatialIOGroupI4O4 ||
      bytes > std::numeric_limits<int>::max())
    return std::nullopt;
  Handle weights{}, scale{};
  if (inputs.size() == 1) {
    // GetFullyConnectedInt4Attributes expands the signed nibbles on the CPU.
    auto original = std::get_if<
        ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt8>>(
        &a->weights);
    if (!original ||
        !HasSymmetricHalfBlockScales(inline_ref, context, block, shape) ||
        original->size() < 2 * bytes || a->scale.size() != 2 * bytes / block)
      return std::nullopt;
    scale.tensor_desc = ::ml_drift::TensorDescriptor(
        src->tensor_desc.GetDataType(), ::ml_drift::TensorStorageType::kBuffer,
        input == block ? ::ml_drift::Layout::kLinear
                       : ::ml_drift::Layout::kHWC);
  } else {
    if (!HasSymmetricHalfBlockScales(inputs[1]->tensor.ref, context, block,
                                     shape))
      return std::nullopt;
    auto w = b->GetTensor(inputs[1]->id), sc = b->GetTensor(inputs[2]->id);
    if (!w.ok() || !sc.ok()) return std::nullopt;
    const auto& wd = w->tensor_desc;
    const auto& sd = sc->tensor_desc;
    const bool linear = sd.GetLayout() == ::ml_drift::Layout::kLinear;
    if ((wd.GetDataType() != ::ml_drift::DataType::kUint8 &&
         wd.GetDataType() != ::ml_drift::DataType::kUint4) ||
        wd.GetStorageType() != ::ml_drift::TensorStorageType::kBuffer ||
        wd.GetBHWCShape() != ::ml_drift::BHWC(1, 1, 1, bytes) ||
        sd.GetDataType() != src->tensor_desc.GetDataType() ||
        linear != (input == block) ||
        (!linear && sd.GetLayout() != ::ml_drift::Layout::kHWC) ||
        sd.GetBHWCShape() !=
            (linear ? ::ml_drift::BHWC(1, 1, 1, output)
                    : ::ml_drift::BHWC(1, 1, output / 4, 4 * (input / block))))
      return std::nullopt;
    weights = *w;
    scale = *sc;
  }
  auto precision = b->GetConvPrecision(src->tensor_desc.GetDataType());
  auto out_shape = dst->tensor_desc.GetBHWCShape();
  if (!::ml_drift::IsFullyConnectedRecommended(b->gpu_info(), precision, shape,
                                               out_shape))
    return std::nullopt;
  ::ml_drift::ExternalWeights ext;
  ext.shape = shape;
  ext.desc = desc;
  ext.scale = &scale.tensor_desc;
  ext.scale_zp_shape = a->scale.shape;
  auto kernel = ::ml_drift::CreateFullyConnectedExternalWeights(
      b->gpu_info(), precision, src->tensor_desc, dst->tensor_desc, ext,
      nullptr, &out_shape);
  if (!kernel.ok()) return std::nullopt;
  return SharedProjection{weights, scale, shape, kernel->work_group_size_.y,
                          std::nullopt};
}

void PrepareInline(const ::ml_drift::GraphFloat32& graph,
                   const ::ml_drift::Node& fc, ::ml_drift::GpuModelBuilder* b,
                   SharedProjection* p) {
  if (graph.FindInputs(fc.id).size() != 1) return;
  if (p->zero_point) {
    const auto& a =
        std::any_cast<const ::ml_drift::FullyConnectedInt8Attributes&>(
            fc.operation.attributes);
    const auto dtype = p->scale.tensor_desc.GetDataType();
    p->weights =
        b->AddConstantTensor(::ml_drift::GetTensorDescriptorForWeightsLayout(
            a.weights, b->GetFullyConnectedInt8WeightsDesc(p->shape)));
    p->scale = b->AddConstantTensor(::ml_drift::ScaleOrZeroPointToTensorDesc(
        b->gpu_info(), a.scale, dtype));
    ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kFloat32>
        zero_point;
    zero_point.shape = a.zero_point.shape;
    zero_point.data.assign(a.zero_point.Data(),
                           a.zero_point.Data() + a.zero_point.size());
    *p->zero_point =
        b->AddConstantTensor(::ml_drift::ScaleOrZeroPointToTensorDesc(
            b->gpu_info(), zero_point, dtype));
    return;
  }
  const auto& a =
      std::any_cast<const ::ml_drift::FullyConnectedInt4Attributes&>(
          fc.operation.attributes);
  const auto& w = std::get<
      ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt8>>(
      a.weights);
  auto weights = ::ml_drift::GetTensorDescriptorForWeightsLayout(
      w, b->GetFullyConnectedInt4WeightsDesc(p->shape));
  auto scale = ::ml_drift::ScaleOrZeroPointToTensorDesc(
      b->gpu_info(), a.scale, p->scale.tensor_desc.GetDataType());
  p->weights = b->AddConstantTensor(std::move(weights));
  p->scale = b->AddConstantTensor(std::move(scale));
}

const ::ml_drift::Node* Producer(const ::ml_drift::GraphFloat32& graph,
                                 const ::ml_drift::Value* value,
                                 const std::string& type) {
  auto* node = graph.FindProducer(value->id);
  return node && node->operation.type == type ? node : nullptr;
}

// The folded gate and down run at the join. Check the original execution
// order before the selector reserves any node or prepares inline constants.
bool FoldWindowHasPrivateWrites(
    const ::ml_drift::GraphFloat32& graph, const SharedExpert& match,
    const ::ml_drift::Node& row_mul, const ::ml_drift::CreateGpuModelInfo& info,
    const std::set<::ml_drift::ValueId>* shared_ids) {
  if (!shared_ids) return false;
  const auto internal = [&](const ::ml_drift::Value* v) {
    return v && graph.FindProducer(v->id) && !graph.IsGraphOutput(v->id) &&
           !v->tensor.is_variable_input && !info.predefined.contains(v->id) &&
           !info.external_mutable_tensors.contains(v->id) &&
           !info.external_immutable_tensors.contains(v->id) &&
           !shared_ids->count(v->id);
  };
  // In the unfolded graph even the row multiply can link into an upstream
  // producer. If that can advance an external side read, bound its earliest
  // dispatch by partition entry. A graph input has no such producer and
  // LinkNodes cannot absorb the multiply at a multi-use or exposed output.
  bool check_prefix = false;
  const auto factors = graph.FindInputs(row_mul.id);
  if (factors.size() == 2) {
    for (int i = 0; i < 2; ++i) {
      const auto* anchor = factors[i];
      const auto* producer = graph.FindProducer(anchor->id);
      if (!internal(factors[1 - i]) && producer &&
          producer->operation.type != ::ml_drift::ToString(Op::kConstant) &&
          !graph.IsGraphOutput(anchor->id) &&
          graph.FindConsumers(anchor->id).size() == 1) {
        check_prefix = true;
      }
    }
  }

  // LinkNodes appends side inputs, replaces the destination and revisits the
  // same producer. Bound the other end of every such move by the consumer's
  // original position, including transitive links after the join.
  std::set<::ml_drift::NodeId> moved = match.replaced;
  std::vector<::ml_drift::NodeId> pending{match.add};
  while (!pending.empty()) {
    const ::ml_drift::NodeId id = pending.back();
    pending.pop_back();
    if (moved.count(id)) continue;
    const auto type =
        ::ml_drift::OperationTypeFromString(graph.GetNode(id)->operation.type);
    switch (type) {
      case Op::kSoftmax:
      case Op::kFullyConnected:
      case Op::kFullyConnectedInt4:
      case Op::kFullyConnectedInt8:
      case Op::kMean:
      case Op::kReduceSum:
      case Op::kReduceMaximum:
      case Op::kReduceMinimum:
      case Op::kReduceProduct:
        // These start a separate dispatch. The pin's ADD/reduce exception
        // is checked on the edge below.
        continue;
      case Op::kMul: {
        const auto inputs = graph.FindInputs(id);
        const auto outputs = graph.FindOutputs(id);
        // With neither operand at output shape, either input order selects
        // CreateElementwiseTwoInputWithBroadcast, a non-linkable dispatch.
        if (inputs.size() == 2 && outputs.size() == 1 &&
            inputs[0]->tensor.shape != outputs[0]->tensor.shape &&
            inputs[1]->tensor.shape != outputs[0]->tensor.shape) {
          continue;
        }
        [[fallthrough]];
      }
      case Op::kAdd:
      case Op::kAbs:
      case Op::kSigmoid:
        moved.insert(id);
        break;
      default:
        return false;
    }
    for (const auto* v : graph.FindOutputs(id)) {
      for (const auto* consumer : graph.FindConsumers(v->id)) {
        // TryAddThenReduce can emit the reduction at this ADD.
        if (type == Op::kAdd && std::any_cast<::ml_drift::ReduceAttributes>(
                                    &consumer->operation.attributes)) {
          return false;
        }
        pending.push_back(consumer->id);
      }
    }
  }

  // The contiguous span now bounds both read points, including upstream links.
  // Check *every* intervening dispatch, not just the two branches. For an
  // independent operation require its uses to stay inside this same span:
  // a later consumer (e.g. ADD -> SUM) could otherwise write at its producer.
  // SSA preserves private read dependencies. No writer in the span can alias
  // an external read, regardless of which IDs alias on this invocation.
  const auto plan = graph.nodes();
  const auto is_moved = [&](const ::ml_drift::Node* n) {
    return moved.count(n->id);
  };
  const auto first = check_prefix
                         ? plan.begin()
                         : std::find_if(plan.begin(), plan.end(), is_moved);
  const auto end = std::find_if(plan.rbegin(), plan.rend(), is_moved).base();
  std::set<::ml_drift::NodeId> window;
  for (auto it = first; it != end; ++it) window.insert((*it)->id);
  for (auto it = first; it != end; ++it) {
    const ::ml_drift::Node& node = **it;
    const bool independent = !moved.count(node.id);
    if (independent) {
      // These lowerings write only their declared outputs and temporaries.
      // An unknown/custom operation could also update a bound input in place.
      switch (::ml_drift::OperationTypeFromString(node.operation.type)) {
        case Op::kConstant:
          continue;  // Reserved before ConvertOperations; no dispatch.
        case Op::kMaximum:
        case Op::kMinimum: {
          // Softmax capping emits unary elementwise ops with inline bounds.
          // Each writes its declared output, including when linked to its FC.
          const auto* attr = std::any_cast<::ml_drift::ElementwiseAttributes>(
              &node.operation.attributes);
          if (!attr || !::ml_drift::HoldsFloatScalar(attr->param) ||
              graph.FindInputs(node.id).size() != 1 ||
              graph.FindOutputs(node.id).size() != 1) {
            return false;
          }
          break;
        }
        case Op::kAbs:
        case Op::kAdd:
        case Op::kCopy:
        case Op::kDiv:
        case Op::kFullyConnected:
        case Op::kFullyConnectedInt4:
        case Op::kFullyConnectedInt8:
        case Op::kMul:
        case Op::kReduceSum:
        case Op::kSigmoid:
        case Op::kSoftmax:
        case Op::kTopK:
          break;
        default:
          return false;
      }
    }
    for (const auto* v : graph.FindOutputs(node.id)) {
      if (!internal(v)) return false;
      if (independent) {
        for (const auto* use : graph.FindConsumers(v->id))
          if (!window.count(use->id)) return false;
      }
    }
  }
  return true;
}

// Match backwards from the exact two operands consumed by the MoE. Keep the
// FC and its finite bounds in their original dispatch. The caller rechecks
// the full scheduling window after adding these four nodes.
bool MatchRouter(const ::ml_drift::GraphFloat32& graph,
                 const std::set<::ml_drift::NodeId>& consumed,
                 const ::ml_drift::CreateGpuModelInfo& info,
                 const std::set<::ml_drift::ValueId>& shared_ids,
                 ::ml_drift::GpuModelBuilder* builder, SharedExpert* match) {
  using Type = ::ml_drift::DataType;
  const auto& inputs = match->moe_inputs;
  const auto* a =
      std::any_cast<MoeExpertsAttributes>(&match->moe->operation.attributes);
  if (!a || a->num_experts != 256 || a->num_active_experts != 8 ||
      builder->gpu_info().GetMaxWorkGroupSizeForX() < 64)
    return false;
  const auto producer = [&](const ::ml_drift::Value* v, Op op) {
    return Producer(graph, v, ::ml_drift::ToString(op));
  };
  const auto single =
      [&](const ::ml_drift::Node* n) -> const ::ml_drift::Value* {
    const auto args = graph.FindInputs(n->id);
    return args.size() == 1 ? args.front() : nullptr;
  };
  const auto vector = [&](const ::ml_drift::Value* v, int channels, Type type) {
    if (!v || v->quant_params ||
        v->tensor.shape != ::ml_drift::BHWC(1, 1, 1, channels))
      return false;
    const auto h = builder->GetTensor(v->id);
    if (!h.ok()) return false;
    const auto& d = h->tensor_desc;
    return d.GetBHWCShape() == v->tensor.shape && d.GetDataType() == type &&
           (d.GetLayout() == ::ml_drift::Layout::kHWC ||
            d.GetLayout() == ::ml_drift::Layout::kBHWC);
  };
  const auto* top = producer(inputs[2], Op::kTopK);
  const auto* div = producer(inputs[1], Op::kDiv);
  if (!top || !div || !single(top)) return false;
  const auto outputs = graph.FindOutputs(top->id);
  const auto factors = graph.FindInputs(div->id);
  if (outputs.size() != 2 || outputs[1] != inputs[2] || factors.size() != 2 ||
      factors[0] != outputs[0])
    return false;
  const auto* sum = producer(factors[1], Op::kReduceSum);
  const auto* softmax = producer(single(top), Op::kSoftmax);
  if (!sum || !softmax || single(sum) != factors[0] || !single(softmax))
    return false;
  const auto* k =
      std::any_cast<::ml_drift::TopKAttributes>(&top->operation.attributes);
  const auto* axis = std::any_cast<::ml_drift::SoftmaxAttributes>(
      &softmax->operation.attributes);
  const auto* axes =
      std::any_cast<::ml_drift::ReduceAttributes>(&sum->operation.attributes);
  if (!k || k->k != 8 || !axis || axis->axis != ::ml_drift::Axis::kChannels ||
      !axes ||
      axes->dims != std::set<::ml_drift::Axis>{::ml_drift::Axis::kChannels})
    return false;
  const auto* logits = single(softmax);
  const auto capped = [&](const ::ml_drift::Node* node, float bound) {
    if (!node || !single(node)) return false;
    const auto* e = std::any_cast<::ml_drift::ElementwiseAttributes>(
        &node->operation.attributes);
    const auto* scalar = e ? ::ml_drift::GetIfFloatScalar(&e->param) : nullptr;
    return scalar && *scalar == bound;
  };
  const auto* upper = producer(logits, Op::kMinimum);
  if (!capped(upper, 65504.f) ||
      !capped(producer(single(upper), Op::kMaximum), -65504.f))
    return false;
  // Keep both stored clamp results under delegate ownership even when the
  // clamps precede the scheduling window. An external alias can replace
  // their contents independently of the SSA producer.
  for (const auto* v : {logits, single(upper)}) {
    if (graph.IsGraphOutput(v->id) || v->tensor.is_variable_input ||
        shared_ids.count(v->id) || info.predefined.contains(v->id) ||
        info.external_mutable_tensors.contains(v->id) ||
        info.external_immutable_tensors.contains(v->id))
      return false;
  }
  if (!vector(logits, 256, Type::kFloat16) ||
      !vector(single(top), 256, Type::kFloat16) ||
      !vector(outputs[0], 8, Type::kFloat16) ||
      !vector(inputs[2], 8, Type::kInt32) ||
      !vector(factors[1], 1, Type::kFloat16) ||
      !vector(inputs[1], 8, Type::kFloat16))
    return false;
  // Each required edge was checked above. Reject every additional use.
  if (graph.FindConsumers(single(top)->id).size() != 1 ||
      graph.FindConsumers(outputs[0]->id).size() != 2 ||
      graph.FindConsumers(inputs[2]->id).size() != 1 ||
      graph.FindConsumers(factors[1]->id).size() != 1 ||
      graph.FindConsumers(inputs[1]->id).size() != 1 ||
      graph.FindOutputs(softmax->id).size() != 1 ||
      graph.FindOutputs(sum->id).size() != 1 ||
      graph.FindOutputs(div->id).size() != 1)
    return false;
  for (const auto* n : {softmax, top, sum, div}) {
    if (consumed.count(n->id)) return false;
  }
  match->router_logits = *builder->GetTensor(logits->id);
  match->replaced.insert({softmax->id, top->id, sum->id, div->id});
  return true;
}

}  // namespace

std::optional<SharedExpert> MatchSharedExpert(
    const ::ml_drift::GraphFloat32& graph, ::ml_drift::NodeId first,
    const std::set<::ml_drift::NodeId>& consumed, const TfLiteContext* context,
    const std::set<::ml_drift::ValueId>& external_destinations,
    const ::ml_drift::CreateGpuModelInfo& info,
    ::ml_drift::GpuModelBuilder* builder,
    const std::set<::ml_drift::ValueId>* shared_ids,
    const absl::flat_hash_map<int, int>* fc_weights,
    MetalMoeSelection* selection, std::set<::ml_drift::NodeId>* stock_nodes) {
  if (!context || !builder->gpu_info().IsApiMetal()) return std::nullopt;
  const auto* start = graph.GetNode(first);
  // Routing can precede all three shared-fold branches in execution order.
  const bool router_first =
      start->operation.type == ::ml_drift::ToString(Op::kSoftmax);
  if (router_first) {
    auto probs = graph.FindOutputs(first);
    if (probs.size() != 1) return std::nullopt;
    auto users = graph.FindConsumers(probs[0]->id);
    if (users.size() != 1 ||
        users[0]->operation.type != ::ml_drift::ToString(Op::kTopK))
      return std::nullopt;
    auto top = graph.FindOutputs(users[0]->id);
    if (top.size() != 2) return std::nullopt;
    auto experts = graph.FindConsumers(top[1]->id);
    if (experts.size() != 1 || experts[0]->operation.type != kMoeExpertsType)
      return std::nullopt;
    start = experts[0];
  }
  auto is_fc = [](const ::ml_drift::Node* node) {
    return node && (node->operation.type ==
                        ::ml_drift::ToString(Op::kFullyConnectedInt4) ||
                    node->operation.type ==
                        ::ml_drift::ToString(Op::kFullyConnectedInt8));
  };
  if (!is_fc(start) && start->operation.type != kMoeExpertsType &&
      start->operation.type != ::ml_drift::ToString(Op::kMul))
    return std::nullopt;
  // Any of the three independent branches may be visited first.
  const ::ml_drift::Node* add = start;
  for (int i = 0;
       i < 5 && add->operation.type != ::ml_drift::ToString(Op::kAdd); ++i) {
    auto out = graph.FindOutputs(add->id);
    if (out.size() != 1) return std::nullopt;
    auto users = graph.FindConsumers(out[0]->id);
    if (users.size() != 1) return std::nullopt;
    add = users[0];
  }
  auto args = graph.FindInputs(add->id);
  if (add->operation.type != ::ml_drift::ToString(Op::kAdd) ||
      args.size() != 2 || graph.FindOutputs(add->id).size() != 1)
    return std::nullopt;
  // A two-input reduction adds in its accumulator precision. Writing the
  // joined tensor here would round that sum before the reduction.
  // Match the GraphFloat32 selector in c54ce84d's reduce_parser.cc. The
  // ADD arity and output count were checked above. It accepts any axes.
  const auto consumers = graph.FindConsumers(graph.FindOutputs(add->id)[0]->id);
  if (args[0]->tensor.shape == args[1]->tensor.shape && consumers.size() == 1 &&
      consumers.front()) {
    switch (::ml_drift::OperationTypeFromString(
        consumers.front()->operation.type)) {
      case Op::kMean:
      case Op::kReduceMaximum:
      case Op::kReduceMinimum:
      case Op::kReduceProduct:
      case Op::kReduceSum:
        return std::nullopt;
      default:
        break;
    }
  }
  if (!Producer(graph, args[0], kMoeExpertsType)) std::swap(args[0], args[1]);
  const auto* moe = Producer(graph, args[0], kMoeExpertsType);
  const auto* mul = Producer(graph, args[1], ::ml_drift::ToString(Op::kMul));
  if (!moe || !mul) return std::nullopt;
  auto inputs = graph.FindInputs(moe->id);
  const auto* attr =
      std::any_cast<MoeExpertsAttributes>(&moe->operation.attributes);
  if (!attr || inputs.size() != 10 || !attr->ff_gate_scale) return std::nullopt;
  auto factors = graph.FindInputs(mul->id);
  if (factors.size() != 2) return std::nullopt;
  if (!is_fc(graph.FindProducer(factors[0]->id)))
    std::swap(factors[0], factors[1]);
  const ::ml_drift::Node* down = graph.FindProducer(factors[0]->id);
  const ::ml_drift::Node* sig =
      Producer(graph, factors[1], ::ml_drift::ToString(Op::kSigmoid));
  if (!is_fc(down) || !sig || graph.FindInputs(down->id).empty() ||
      graph.FindInputs(sig->id).size() != 1)
    return std::nullopt;
  const ::ml_drift::Node* glu =
      Producer(graph, graph.FindInputs(down->id)[0], kSwigluType);
  const ::ml_drift::Node* sum = Producer(graph, graph.FindInputs(sig->id)[0],
                                         ::ml_drift::ToString(Op::kReduceSum));
  if (!glu || !sum || graph.FindInputs(glu->id).size() != 1 ||
      graph.FindInputs(sum->id).size() != 1)
    return std::nullopt;
  const ::ml_drift::Node* fc =
      Producer(graph, graph.FindInputs(glu->id)[0], down->operation.type);
  const ::ml_drift::Node* dot = Producer(graph, graph.FindInputs(sum->id)[0],
                                         ::ml_drift::ToString(Op::kMul));
  if (!fc || !dot || graph.FindInputs(fc->id).empty() ||
      graph.FindInputs(fc->id)[0] != inputs[0])
    return std::nullopt;
  auto spec = std::any_cast<GluAttributes>(&glu->operation.attributes);
  auto reduce =
      std::any_cast<::ml_drift::ReduceAttributes>(&sum->operation.attributes);
  int h = attr->model_dim, k = graph.FindInputs(down->id)[0]->tensor.shape.c;
  const int gate_block = MoeDecodeBlockSize(h, attr->ff_gate_scale->shape.i);
  const int down_block = MoeDecodeBlockSize(
      attr->hidden_dim, attr->linear_scale ? attr->linear_scale->shape.i : 0);
  if (!spec || !reduce ||
      reduce->dims != std::set<::ml_drift::Axis>{::ml_drift::Axis::kChannels} ||
      spec->activation != GluActivation::kSilu ||
      (spec->gate_size > 0 && spec->gate_size != k) || gate_block == 0 ||
      down_block == 0 || k <= 0 || k > std::numeric_limits<int>::max() / 2 ||
      k % down_block)
    return std::nullopt;
  auto token = builder->GetTensor(inputs[0]->id);
  if (!token.ok()) return std::nullopt;
  auto dtype = token->tensor_desc.GetDataType();
  auto vector = [&](const ::ml_drift::Value& v, int c) {
    auto t = builder->GetTensor(v.id);
    return t.ok() && !v.quant_params &&
           t->tensor_desc.GetBHWCShape() == ::ml_drift::BHWC(1, 1, 1, c) &&
           t->tensor_desc.GetDataType() == dtype;
  };
  SharedExpert match{};
  match.scalar_first = graph.FindInputs(mul->id)[0] == factors[1];
  match.shared_block = gate_block;
  // Predict which producer LinkNodes attaches to this equal-shape ADD.
  // LinkNodes can also attach MUL to the down FC earlier, if the scalar
  // (reduce_sum -> sigmoid) is ready and down is the non-broadcast input 0.
  const auto plan = graph.nodes();
  auto position = [&](const ::ml_drift::Node* n) {
    return std::find(plan.begin(), plan.end(), n);
  };
  const auto routed_at = position(moe);
  const auto mul_at = position(mul);
  const auto down_at = position(down);
  const bool down_links_mul =
      graph.FindInputs(mul->id)[0] == factors[0] && position(sum) < down_at;
  if (mul_at < routed_at) {
    match.linked_add_input = SharedExpert::AddInput::kRouted;
  } else if (routed_at < (down_links_mul ? down_at : mul_at)) {
    match.linked_add_input = SharedExpert::AddInput::kWeighted;
  } else {
    match.linked_add_input = SharedExpert::AddInput::kNeither;
  }
  match.add = add->id;
  match.moe = moe;
  match.moe_inputs = inputs;
  for (auto [node, size] : {std::pair{fc, 2 * k},
                            {glu, k},
                            {down, h},
                            {dot, h},
                            {sum, 1},
                            {sig, 1},
                            {mul, h},
                            {moe, h}}) {
    auto outs = graph.FindOutputs(node->id);
    if (consumed.count(node->id) || outs.size() != 1) return std::nullopt;
    const auto id = outs[0]->id;
    if (!vector(*outs[0], size) || graph.FindConsumers(id).size() != 1)
      return std::nullopt;
    match.replaced.insert(node->id);
  }
  if (!match.replaced.count(start->id) || match.replaced.size() != 8 ||
      !vector(*graph.FindOutputs(add->id)[0], h) ||
      !FoldWindowHasPrivateWrites(graph, match, *dot, info, shared_ids))
    return std::nullopt;
  // A failed extension leaves the shared fold available at its original first
  // node.
  const auto original_nodes = match.replaced;
  if (MatchRouter(graph, consumed, info, *shared_ids, builder, &match) &&
      !FoldWindowHasPrivateWrites(graph, match, *dot, info, shared_ids)) {
    match.router_logits.reset();
    match.replaced = original_nodes;
  }
  if (!match.replaced.count(first)) return std::nullopt;
  auto dst = builder->GetTensor(graph.FindOutputs(add->id)[0]->id);
  auto layout = dst->tensor_desc.GetLayout();
  if (layout != ::ml_drift::Layout::kHWC && layout != ::ml_drift::Layout::kBHWC)
    return std::nullopt;
  auto weight_ref = [&](const ::ml_drift::Node& n) {
    if (!fc_weights) return -1;
    const auto ref = graph.FindOutputs(n.id).front()->tensor.ref;
    const auto it = fc_weights->find(ref);
    return it == fc_weights->end() ? -1 : it->second;
  };
  auto gate = Projection(graph, *fc, h, 2 * k, gate_block, *context, builder,
                         weight_ref(*fc));
  auto linear = Projection(graph, *down, k, h, down_block, *context, builder,
                           weight_ref(*down));
  if (!gate || !linear) return std::nullopt;
  match.gate_up = *gate;
  match.down = *linear;
  // Probe the very same routed decode predicate before suppressing any node.
  if (!CreateMoeExpertsFromNode(info, inputs, graph.FindOutputs(moe->id), *moe,
                                builder, &match, true, &external_destinations,
                                selection, context)
           .ok()) {
    if (!router_first) stock_nodes->insert(moe->id);
    return std::nullopt;
  }
  auto dot_args = graph.FindInputs(dot->id);
  if (dot_args.size() == 2) {
    match.row_first = dot_args[0] != inputs[0];
    if (match.row_first) std::swap(dot_args[0], dot_args[1]);
    // For equal shapes ConvertOperations puts the later producer first.
    auto written = [&](const ::ml_drift::Value* value) {
      const auto* producer = graph.FindProducer(value->id);
      if (!producer) return std::ptrdiff_t{-1};
      if (producer->operation.type == ::ml_drift::ToString(Op::kConstant))
        return std::ptrdiff_t{
            0};  // Default tensor_usages entry in ConvertOperations.
      return position(producer) - plan.begin();
    };
    if (written(dot_args[0]) != written(dot_args[1]))
      match.row_first = written(dot_args[1]) > written(dot_args[0]);
    if (dot_args[0] != inputs[0] || !vector(*dot_args[1], h))
      return std::nullopt;
    auto row = builder->GetTensor(dot_args[1]->id);
    if (row->tensor_desc.GetLayout() != ::ml_drift::Layout::kHWC)
      return std::nullopt;
    match.row = *row;
  } else {
    auto e = std::any_cast<::ml_drift::ElementwiseAttributes>(
        &dot->operation.attributes);
    if (dot_args.size() != 1 || dot_args[0] != inputs[0] || !e)
      return std::nullopt;
    match.row_first = e->runtime_tensor_is_second;
    auto row = std::get_if<
        ::ml_drift::Tensor<::ml_drift::Linear, ::ml_drift::DataType::kFloat32>>(
        &e->param);
    if (row && row->shape.v == h && row->size() == h) {
      match.row = builder->AddConstantTensor(*row, dtype);
    } else {
      auto spatial = std::get_if<::ml_drift::TensorFloat32>(&e->param);
      if (!spatial || spatial->shape != ::ml_drift::BHWC(1, 1, 1, h) ||
          spatial->size() != h)
        return std::nullopt;
      match.row = builder->AddConstantTensor(*spatial, dtype);
    }
  }
  PrepareInline(graph, *fc, builder, &match.gate_up);
  PrepareInline(graph, *down, builder, &match.down);
  return match;
}

void BindSharedProjection(::ml_drift::GPUOperation* op,
                          const SharedProjection& p) {
  ::ml_drift::BufferDescriptor tiles;
  tiles.element_type = ::ml_drift::DataType::kUint32;
  tiles.element_size = p.zero_point ? 4 : 2;
  op->AddSrcBuffer("shared_w", tiles);
  op->AddSrcTensor("shared_scale", p.scale.tensor_desc);
}

namespace {
// A pass writes a whole subtile, including the last one.
int ProjectionTile(int tile, int rows, int threads) {
  while (tile > 1 && tile * rows > threads) {
    tile /= 2;
  }
  return tile;
}

// Redistribute the dense FC's original reduction rows over physical lanes.
// A small down tile can have fewer lanes than logical rows. Each logical
// accumulator still visits the same input slices. As in
// ::ml_drift::fc::GetReductionCode, its owner keeps the left operand in a
// register and publishes the right operands through threadgroup memory.
std::string DensePass(const SharedProjection& p, int output_slices, int offset,
                      int tile, int threads, int block, Precision precision,
                      const std::string& input, const std::string& result) {
  const int cols = ProjectionTile(tile, p.rows, threads);
  const bool blocked = p.shape.i != block;
  std::string body = R"(
  for (int start = 0; start < TILE; start += COLS) {
    AccType lane_acc[(ROWS * COLS + THREADS - 1) / THREADS];
    for (int slot = shared_lane; slot < ROWS * COLS; slot += THREADS) {
      int row = slot % ROWS;
      int s = shared_base + start + slot / ROWS;
      int out_s = s + OFFSET;
      AccType acc = ucl::Init<AccType>(0.f);
      if (s < OUTPUT_SLICES) {
)";
  // Keep the runtime trip counts used by the dense FC. Specializing short
  // sums here alone exposes different reassociations under Metal fast math.
  if (p.zero_point) {
    body += "        {\n          Type w_scale, w_bias;\n";
    body += absl::StrReplaceAll(
        ::ml_drift::fc::ReadScaleZeroPointLinear(
            "out_s", ::ml_drift::OHWI(p.shape.o, 1, 1, 1), true,
            ::ml_drift::DataType::kInt8),
        {{"args.weights_scale", "args.shared_scale"},
         {"args.weights_zero_point", "args.shared_zero_point"}});
    body += "          for (int i = row; i < INPUT.Slices(); i += ROWS) {\n";
  } else if (blocked) {
    body +=
        R"(        for (int b = row; b < args.shared_scale.Slices(); b += ROWS) {
          Type scale = args.shared_scale.Read(out_s, 0, b);
          Type bias = -scale * ucl::Init<Type>(8.f);
          for (int sub = 0; sub < args.src_group_size; ++sub) {
            int i = b * args.src_group_size + sub;
)";
  } else {
    body += R"(        {
          Type scale = args.shared_scale.Read(out_s);
          Type bias = -scale * ucl::Init<Type>(8.f);
          for (int i = row; i < INPUT.Slices(); i += ROWS) {
)";
  }
  body += "            Type x = INPUT.Read(0, 0, i, 0);\n";
  if (p.zero_point) {
    body +=
        R"(            uint4 w = args.shared_w.Read(i * MATRIX_SLICES + out_s);
            Type w0, w1, w2, w3;
            ucl::U32x4ToU8x16AsVec4x4<Scalar>(w, w0, w1, w2, w3);
)";
    body +=
        ::ml_drift::fc::WeightsScaleAddBias("w_scale", "w_bias", true, false);
  } else {
    body +=
        R"(            uint2 w = args.shared_w.Read(i * MATRIX_SLICES + out_s);
            Type w0, w1, w2, w3;
            ucl::U32x2ToU4x16AsVec4x4<Scalar>(w, w0, w1, w2, w3);
)";
    body += ::ml_drift::fc::WeightsScaleAddBias("scale", "bias", true, false);
  }
  body += ::ml_drift::fc::AccumulateFloat("acc", "x", precision, true, false);
  body += R"(          }
        }
      }
      lane_acc[slot / THREADS] = acc;
      shared_partial[slot] = acc;
    }
    for (int stride = ROWS / 2; stride > 0; stride /= 2) {
      ucl::SyncThreads<WorkGroup, Local>();
      for (int slot = shared_lane; slot < ROWS * COLS; slot += THREADS) {
        if (slot % ROWS < stride) {
          lane_acc[slot / THREADS] += shared_partial[slot + stride];
          shared_partial[slot] = lane_acc[slot / THREADS];
        }
      }
    }
    for (int slot = shared_lane; slot < ROWS * COLS; slot += THREADS) {
      if (slot % ROWS == 0)
        RESULT[start + slot / ROWS] = ucl::Convert<Type>(lane_acc[slot / THREADS]);
    }
    ucl::SyncThreads<WorkGroup, Local>();
  }
)";
  const std::string scalar = precision == Precision::kF32 ? "float" : "half";
  return absl::StrReplaceAll(
      body, {{"AccType", precision == Precision::kF16 ? "half4" : "float4"},
             {"Type", scalar + "4"},
             {"Scalar", scalar},
             {"INPUT", input},
             {"RESULT", result},
             {"ROWS", std::to_string(p.rows)},
             {"TILE", std::to_string(tile)},
             {"COLS", std::to_string(cols)},
             {"THREADS", std::to_string(threads)},
             {"OFFSET", std::to_string(offset)},
             {"OUTPUT_SLICES", std::to_string(output_slices)},
             {"MATRIX_SLICES", std::to_string(p.shape.o / 4)}});
}

// Match ML Drift Reduce::kSum's Apple channel reduction. The small-vector
// path uses one logical reducer. Larger vectors use up to 256 partials.
std::string DotCode(const SharedExpert& e, int threads) {
  const int slices = e.gate_up.shape.i / 4;
  int width = 1;
  while (2 * width <= std::min(slices, 256)) width *= 2;
  if (width < 16) width = 1;
  const bool linear =
      e.row.tensor_desc.GetLayout() == ::ml_drift::Layout::kLinear;
  const std::string token = "args.src.Read(0, 0, i, 0)";
  const std::string row =
      linear ? "args.shared_row.Read(i)" : "args.shared_row.Read(0, 0, i)";
  std::string code = absl::StrCat(
      "  if (shared_base == 0) {\n", "    for (int r = shared_lane; r < ",
      width, "; r += ", threads, ") {\n",
      "      float4 v = ucl::Init<float4>(0.f);\n",
      "      for (int i = r; i < args.src.Slices(); i += ", width, ") {\n",
      // MSL 1.6.3: preserve the standalone MUL store before the F32 sum.
      "#pragma METAL fp math_mode(safe)\n"
      "#pragma METAL fp contract(off)\n",
      "        args.src::type product = ", e.row_first ? row : token, " * ",
      e.row_first ? token : row, ";\n",
      "        v += (ucl::Convert<float4>(product));\n",
      "      }\n      dot_partial[r] = v;\n    }\n");
  int offset = 1;
  while (width / (4 * offset) >= 8) {
    code +=
        absl::StrCat("    ucl::SyncThreads<WorkGroup, Local>();\n",
                     "    for (int r = shared_lane; r < ", width / (4 * offset),
                     "; r += ", threads, ") {\n", "      int t = r * ",
                     4 * offset, ";\n", "      float4 v = dot_partial[t];\n");
    for (int j = 1; j < 4; ++j)
      code += absl::StrCat("      v += (dot_partial[t + ", j * offset, "]);\n");
    code += "      dot_partial[t] = v;\n    }\n";
    offset *= 4;
  }
  code +=
      "    ucl::SyncThreads<WorkGroup, Local>();\n    if (shared_lane == 0) {\n"
      "      float4 v = dot_partial[0];\n";
  for (int i = offset; i < width; i += offset)
    code += absl::StrCat("      v += (dot_partial[", i, "]);\n");
  code +=
      "      v.x += (v.y); v.x += (v.z); v.x += (v.w);\n"
      "      args.shared_dot.Write(ucl::Convert<args.shared_dot::type>(v), 0, "
      "0, 0, 0);\n"
      "    }\n  }\n";
  return code;
}

std::string TileSetup(const SharedProjection& projection, int tile,
                      ::ml_drift::int3 group, Precision precision) {
  const int threads = group.x * group.y;
  const int slots =
      projection.rows * ProjectionTile(tile, projection.rows, threads);
  return absl::StrCat(
      "  __local ", precision == Precision::kF16 ? "half4" : "float4",
      " shared_partial[", slots, "];\n",
      "  int shared_lane = ucl::GetLocalId<1>() * ", group.x,
      " + ucl::GetLocalId<0>();\n",
      "  int shared_base = ucl::GetGroupId<0>() * ", tile, ";\n");
}
}  // namespace

void AddSharedGateCode(const SharedExpert& e, int routes, int routed_slices,
                       ::ml_drift::int3 group, int block, Precision precision,
                       ::ml_drift::GPUOperation* op) {
  const int slices = e.gate_up.shape.o / 8;
  const int threads = group.x * group.y;
  const int tile = ProjectionTile(group.x, e.gate_up.rows, threads);
  const int routed_tiles = ::ml_drift::DivideRoundUp(routed_slices, group.x);
  const int shared_planes =
      ::ml_drift::DivideRoundUp(slices, tile * routed_tiles);
  op->SetGridSize(
      ::ml_drift::int3(routed_slices, group.y, routes + shared_planes));
  const std::string prefix = absl::StrCat(
      TileSetup(e.gate_up, tile, group, precision),
      "  __local volatile args.dst::type shared_gate[", tile, "];\n",
      "  __local volatile args.dst::type shared_up[", tile, "];\n",
      "  __local float4 dot_partial[", std::min(256, e.gate_up.shape.i / 4),
      "];\n", "  if (ucl::GetGroupId<2>() >= ", routes, ") {\n",
      "    shared_base += (ucl::GetGroupId<2>() - ", routes, ") * ",
      tile * routed_tiles, ";\n", "    if (shared_base >= ", slices,
      ") return;\n", DotCode(e, threads),
      DensePass(e.gate_up, slices, 0, tile, threads, block, precision,
                "args.src", "shared_gate"),
      DensePass(e.gate_up, slices, slices, tile, threads, block, precision,
                "args.src", "shared_up"),
      "    if (shared_lane < ", tile, " && shared_base + shared_lane < ",
      slices, ") {\n",
      "      float4 gate = ucl::Convert<float4>(shared_gate[shared_lane]);\n",
      "      float4 up = ucl::Convert<float4>(shared_up[shared_lane]);\n",
      "      float4 sig = 1.0f / (1.0f + exp(-gate));\n",
      "      float4 act = gate * sig;\n",
      "      float4 res = act * up;\n"
      "      args.dst::type res_value = ucl::Convert<args.dst::type>(res);\n"
      "      args.shared_hidden.Write(res_value, "
      "0, 0, shared_base + shared_lane, 0);\n",
      "    }\n    return;\n  }\n");
  op->code_ += "\n" + prefix;
}

std::string SharedCombineCode(const SharedExpert& e) {
  // Use the predicted link order to reproduce the stored inputs of the ADD.
  // Keep the reference sigmoid's math functions and division mode.
  std::string code =
      R"(  args.dst::type dot_value = args.shared_dot.Read(0, 0, 0, 0);
  args.dst::type one = ucl::Init<args.dst::type>(1.0f);
  volatile args.dst::type stored_sigmoid = one / (one + exp(-dot_value));
)";
  code += e.linked_add_input == SharedExpert::AddInput::kRouted
              ? "  args.dst::type routed = res_value;\n"
              : "  volatile args.dst::type routed = res_value;\n";
  code +=
      "  args.dst::type factor = "
      "ucl::Init<args.dst::type>(stored_sigmoid.x);\n";
  const char* product = e.scalar_first ? "factor * shared_down[col]"
                                       : "shared_down[col] * factor";
  if (e.linked_add_input == SharedExpert::AddInput::kWeighted) {
    // MUL is the primary producer in the linked MUL -> ADD shader.
    absl::StrAppend(&code, "  args.dst::type weighted = ", product, ";\n",
                    "  res_value = weighted + routed;\n");
  } else {
    // Preserve the reference buffer store before the following ADD.
    absl::StrAppend(&code, "  volatile args.dst::type weighted;\n  {\n",
                    "#pragma METAL fp math_mode(safe)\n"
                    "#pragma METAL fp contract(off)\n",
                    "    weighted = ", product, ";\n  }\n",
                    e.linked_add_input == SharedExpert::AddInput::kRouted
                        ? "  res_value = routed + weighted;\n"
                        : "  res_value = weighted + routed;\n");
  }
  return code;
}

bool SharedTileFits(const SharedProjection& projection, int tile, int threads) {
  return tile % ProjectionTile(tile, projection.rows, threads) == 0;
}

std::string SharedDownCode(const SharedExpert& e, int tile,
                           ::ml_drift::int3 group, int block,
                           Precision precision) {
  const int threads = group.x * group.y;
  return absl::StrCat(
      TileSetup(e.down, tile, group, precision),
      "  __local volatile args.dst::type shared_down[", tile, "];\n",
      DensePass(e.down, e.down.shape.o / 4, 0, tile, threads, block, precision,
                "args.shared_hidden", "shared_down"));
}
}  // namespace litert::ml_drift
