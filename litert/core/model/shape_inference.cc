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

#include "litert/core/model/shape_inference.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/core/model/model.h"
#include "litert/core/model/ops/broadcast_args.h"
#include "litert/core/model/ops/broadcast_to.h"
#include "litert/core/model/ops/concatenation.h"
#include "litert/core/model/ops/convolution.h"
#include "litert/core/model/ops/expand_dims.h"
#include "litert/core/model/ops/fill.h"
#include "litert/core/model/ops/gather.h"
#include "litert/core/model/ops/matmul.h"
#include "litert/core/model/ops/one_hot.h"
#include "litert/core/model/ops/pack.h"
#include "litert/core/model/ops/pad.h"
#include "litert/core/model/ops/pooling.h"
#include "litert/core/model/ops/range.h"
#include "litert/core/model/ops/reductions.h"
#include "litert/core/model/ops/reshape.h"
#include "litert/core/model/ops/select.h"
#include "litert/core/model/ops/shape.h"
#include "litert/core/model/ops/simple_binary.h"
#include "litert/core/model/ops/simple_unary.h"
#include "litert/core/model/ops/slice.h"
#include "litert/core/model/ops/spatial.h"
#include "litert/core/model/ops/split.h"
#include "litert/core/model/ops/squeeze.h"
#include "litert/core/model/ops/tile.h"
#include "litert/core/model/ops/topk.h"
#include "litert/core/model/ops/transpose.h"
#include "litert/core/model/ops/unpack.h"
#include "litert/core/model/shape_inference_types.h"
#include "litert/core/model/subgraph_refs.h"
#include "litert/core/util/flatbuffer_tools.h"

namespace litert::internal {

namespace {

// Concrete context for shape inference within a LiteRtModel graph.
class GraphShapeInferenceContext : public ShapeInferenceContext {
 public:
  GraphShapeInferenceContext(const LiteRtOpT& op,
                             const TensorDataMap& transient_data)
      : op_(op), transient_data_(transient_data) {}

  size_t GetNumInputs() const override { return op_.Inputs().size(); }

  size_t GetNumOutputs() const override { return op_.Outputs().size(); }

  Dims GetInputShape(size_t index) const override {
    if (index >= op_.Inputs().size() || op_.Inputs()[index] == nullptr) {
      return {};
    }
    const auto& tensor = *op_.Inputs()[index];
    if (tensor.Type().first == kLiteRtRankedTensorType) {
      const auto& layout = tensor.Type().second.ranked_tensor_type.layout;
      return Dims(layout.dimensions, layout.dimensions + layout.rank);
    }
    return {};
  }

  absl::Span<const uint8_t> GetInputData(size_t index) const override {
    if (index >= op_.Inputs().size() || op_.Inputs()[index] == nullptr) {
      return {};
    }
    const auto& tensor = *op_.Inputs()[index];
    // Prioritize dynamic/transient data from previous ops in this pass.
    if (auto it = transient_data_.find(&tensor); it != transient_data_.end()) {
      return absl::MakeConstSpan(it->second);
    }
    // Fallback to static weights defined in the model.
    if (tensor.Weights().Buffer().Size() > 0) {
      auto weights = tensor.Weights().Buffer();
      return absl::MakeConstSpan(weights.Data(), weights.Size());
    }
    return {};
  }

  const TflOptions& GetOptions() const override { return GetTflOptions(op_); }

  LiteRtOpCode GetOpCode() const override { return op_.OpCode(); }

  LiteRtElementType GetInputElementType(size_t index) const override {
    if (index >= op_.Inputs().size() || op_.Inputs()[index] == nullptr) {
      return kLiteRtElementTypeNone;
    }
    const auto& tensor = *op_.Inputs()[index];
    if (tensor.Type().first == kLiteRtRankedTensorType) {
      return tensor.Type().second.ranked_tensor_type.element_type;
    } else if (tensor.Type().first == kLiteRtUnrankedTensorType) {
      return tensor.Type().second.unranked_tensor_type.element_type;
    }
    return kLiteRtElementTypeNone;
  }

  const LiteRtOpT* GetOp() const override { return &op_; }

 private:
  const LiteRtOpT& op_;
  const TensorDataMap& transient_data_;
};

}  // namespace

ShapeInferenceEngine::ShapeInferenceEngine(LiteRtModelT* model)
    : model_(model) {
  RegisterStandardOps();
}

ShapeInferenceEngine::ShapeInferenceEngine() { RegisterStandardOps(); }

void ShapeInferenceEngine::RegisterStandardOps() {
  // Helper to bridge legacy inferrers into the new stateless system.
  auto AdaptToStatelessOpInferrer =
      [](OpShapeInferrer legacy_f) -> StatelessOpInferrer {
    return [legacy_f](const ShapeInferenceContext& ctx,
                      InferenceResult& result) {
      const auto* op = ctx.GetOp();
      if (!op || ctx.GetNumOutputs() == 0) {
        return kLiteRtStatusErrorShapeInferenceFailed;
      }
      std::vector<Dims> input_shapes;
      input_shapes.reserve(ctx.GetNumInputs());
      for (size_t i = 0; i < ctx.GetNumInputs(); ++i) {
        input_shapes.push_back(ctx.GetInputShape(i));
      }
      if (result.output_shapes.size() < ctx.GetNumOutputs()) {
        result.output_shapes.resize(ctx.GetNumOutputs());
      }
      return legacy_f(*op, absl::MakeSpan(input_shapes), result.output_shapes);
    };
  };

  RegisterInferrer(kLiteRtOpCodeTflAbs, AdaptToStatelessOpInferrer(InferAbs));
  RegisterInferrer(kLiteRtOpCodeTflCeil, AdaptToStatelessOpInferrer(InferCeil));
  RegisterInferrer(kLiteRtOpCodeTflCos, AdaptToStatelessOpInferrer(InferCos));
  RegisterInferrer(kLiteRtOpCodeTflDequantize,
                   AdaptToStatelessOpInferrer(InferDequantize));
  RegisterInferrer(kLiteRtOpCodeTflElu, AdaptToStatelessOpInferrer(InferElu));
  RegisterInferrer(kLiteRtOpCodeTflExp, AdaptToStatelessOpInferrer(InferExp));
  RegisterInferrer(kLiteRtOpCodeTflFloor,
                   AdaptToStatelessOpInferrer(InferFloor));
  RegisterInferrer(kLiteRtOpCodeTflGelu, AdaptToStatelessOpInferrer(InferGelu));
  RegisterInferrer(kLiteRtOpCodeTflHardSwish,
                   AdaptToStatelessOpInferrer(InferHardSwish));
  RegisterInferrer(kLiteRtOpCodeTflLeakyRelu,
                   AdaptToStatelessOpInferrer(InferLeakyRelu));
  RegisterInferrer(kLiteRtOpCodeTflLog, AdaptToStatelessOpInferrer(InferLog));
  RegisterInferrer(kLiteRtOpCodeTflLogicalNot,
                   AdaptToStatelessOpInferrer(InferLogicalNot));
  RegisterInferrer(kLiteRtOpCodeTflLogistic,
                   AdaptToStatelessOpInferrer(InferLogistic));
  RegisterInferrer(kLiteRtOpCodeTflNeg, AdaptToStatelessOpInferrer(InferNeg));
  RegisterInferrer(kLiteRtOpCodeTflQuantize,
                   AdaptToStatelessOpInferrer(InferQuantize));
  RegisterInferrer(kLiteRtOpCodeTflRelu, AdaptToStatelessOpInferrer(InferRelu));
  RegisterInferrer(kLiteRtOpCodeTflRelu0To1,
                   AdaptToStatelessOpInferrer(InferRelu0To1));
  RegisterInferrer(kLiteRtOpCodeTflRelu6,
                   AdaptToStatelessOpInferrer(InferRelu6));
  RegisterInferrer(kLiteRtOpCodeTflReluN1To1,
                   AdaptToStatelessOpInferrer(InferReluN1To1));
  RegisterInferrer(kLiteRtOpCodeTflRound,
                   AdaptToStatelessOpInferrer(InferRound));
  RegisterInferrer(kLiteRtOpCodeTflRsqrt,
                   AdaptToStatelessOpInferrer(InferRsqrt));
  RegisterInferrer(kLiteRtOpCodeTflSign, AdaptToStatelessOpInferrer(InferSign));
  RegisterInferrer(kLiteRtOpCodeTflSin, AdaptToStatelessOpInferrer(InferSin));
  RegisterInferrer(kLiteRtOpCodeTflSoftmax,
                   AdaptToStatelessOpInferrer(InferSoftmax));
  RegisterInferrer(kLiteRtOpCodeTflLogSoftmax,
                   AdaptToStatelessOpInferrer(InferLogSoftmax));
  RegisterInferrer(kLiteRtOpCodeTflSqrt, AdaptToStatelessOpInferrer(InferSqrt));
  RegisterInferrer(kLiteRtOpCodeTflSquare,
                   AdaptToStatelessOpInferrer(InferSquare));
  RegisterInferrer(kLiteRtOpCodeTflTanh, AdaptToStatelessOpInferrer(InferTanh));
  RegisterInferrer(kLiteRtOpCodeTflEqual,
                   AdaptToStatelessOpInferrer(InferEqual));
  RegisterInferrer(kLiteRtOpCodeTflFloorDiv,
                   AdaptToStatelessOpInferrer(InferFloorDiv));
  RegisterInferrer(kLiteRtOpCodeTflFloorMod,
                   AdaptToStatelessOpInferrer(InferFloorMod));
  RegisterInferrer(kLiteRtOpCodeTflGreater,
                   AdaptToStatelessOpInferrer(InferGreater));
  RegisterInferrer(kLiteRtOpCodeTflGreaterEqual,
                   AdaptToStatelessOpInferrer(InferGreaterEqual));
  RegisterInferrer(kLiteRtOpCodeTflLess, AdaptToStatelessOpInferrer(InferLess));
  RegisterInferrer(kLiteRtOpCodeTflLessEqual,
                   AdaptToStatelessOpInferrer(InferLessEqual));
  RegisterInferrer(kLiteRtOpCodeTflLogicalAnd,
                   AdaptToStatelessOpInferrer(InferLogicalAnd));
  RegisterInferrer(kLiteRtOpCodeTflLogicalOr,
                   AdaptToStatelessOpInferrer(InferLogicalOr));
  RegisterInferrer(kLiteRtOpCodeTflMaximum,
                   AdaptToStatelessOpInferrer(InferMaximum));
  RegisterInferrer(kLiteRtOpCodeTflMinimum,
                   AdaptToStatelessOpInferrer(InferMinimum));
  RegisterInferrer(kLiteRtOpCodeTflNotEqual,
                   AdaptToStatelessOpInferrer(InferNotEqual));
  RegisterInferrer(kLiteRtOpCodeTflPow, AdaptToStatelessOpInferrer(InferPow));
  RegisterInferrer(kLiteRtOpCodeTflPrelu,
                   AdaptToStatelessOpInferrer(InferPrelu));
  RegisterInferrer(kLiteRtOpCodeTflSquaredDifference,
                   AdaptToStatelessOpInferrer(InferSquaredDifference));
  RegisterInferrer(kLiteRtOpCodeTflAdd, AdaptToStatelessOpInferrer(InferAdd));
  RegisterInferrer(kLiteRtOpCodeTflAtan2,
                   AdaptToStatelessOpInferrer(InferAtan2));
  RegisterInferrer(kLiteRtOpCodeTflArgMax,
                   AdaptToStatelessOpInferrer(InferArgMinMax));
  RegisterInferrer(kLiteRtOpCodeTflArgMin,
                   AdaptToStatelessOpInferrer(InferArgMinMax));
  RegisterInferrer(kLiteRtOpCodeTflAveragePool2d,
                   AdaptToStatelessOpInferrer(InferPool2D));
  RegisterInferrer(kLiteRtOpCodeTflBatchMatmul,
                   AdaptToStatelessOpInferrer(InferBatchMatmul));
  RegisterInferrer(kLiteRtOpCodeTflBroadcastTo,
                   AdaptToStatelessOpInferrer(InferBroadcastTo));
  RegisterInferrer(kLiteRtOpCodeTflCast, AdaptToStatelessOpInferrer(InferCast));
  RegisterInferrer(kLiteRtOpCodeTflConcatenation,
                   AdaptToStatelessOpInferrer(InferConcatenation));
  RegisterInferrer(kLiteRtOpCodeTflConv2d,
                   AdaptToStatelessOpInferrer(InferConv2D));
  RegisterInferrer(kLiteRtOpCodeTflConv3d,
                   AdaptToStatelessOpInferrer(InferConv3D));
  RegisterInferrer(kLiteRtOpCodeTflConv3dTranspose,
                   AdaptToStatelessOpInferrer(InferConv3DTranspose));
  RegisterInferrer(kLiteRtOpCodeTflDepthToSpace,
                   AdaptToStatelessOpInferrer(InferDepthToSpace));
  RegisterInferrer(kLiteRtOpCodeTflDepthwiseConv2d,
                   AdaptToStatelessOpInferrer(InferDepthwiseConv2D));
  RegisterInferrer(kLiteRtOpCodeTflDiv, AdaptToStatelessOpInferrer(InferDiv));
  RegisterInferrer(kLiteRtOpCodeTflDynamicUpdateSlice,
                   AdaptToStatelessOpInferrer(InferDynamicUpdateSlice));
  RegisterInferrer(kLiteRtOpCodeTflEmbeddingLookup,
                   AdaptToStatelessOpInferrer(InferEmbeddingLookup));
  RegisterInferrer(kLiteRtOpCodeTflFullyConnected,
                   AdaptToStatelessOpInferrer(InferFullyConnected));
  RegisterInferrer(kLiteRtOpCodeTflGatherNd,
                   AdaptToStatelessOpInferrer(InferGatherNd));
  RegisterInferrer(kLiteRtOpCodeTflHashtableLookup,
                   AdaptToStatelessOpInferrer(InferHashtableLookup));
  RegisterInferrer(kLiteRtOpCodeTflL2Pool2d,
                   AdaptToStatelessOpInferrer(InferPool2D));
  RegisterInferrer(kLiteRtOpCodeTflMaxPool2d,
                   AdaptToStatelessOpInferrer(InferPool2D));
  RegisterInferrer(kLiteRtOpCodeTflMean,
                   AdaptToStatelessOpInferrer(InferReduce));
  RegisterInferrer(kLiteRtOpCodeTflMirrorPad,
                   AdaptToStatelessOpInferrer(InferMirrorPad));
  RegisterInferrer(kLiteRtOpCodeTflMul, AdaptToStatelessOpInferrer(InferMul));
  RegisterInferrer(kLiteRtOpCodeTflOneHot,
                   AdaptToStatelessOpInferrer(InferOneHot));
  RegisterInferrer(kLiteRtOpCodeTflPad, AdaptToStatelessOpInferrer(InferPad));
  RegisterInferrer(kLiteRtOpCodeTflPadv2,
                   AdaptToStatelessOpInferrer(InferPadv2));
  RegisterInferrer(kLiteRtOpCodeTflReduceAll,
                   AdaptToStatelessOpInferrer(InferReduce));
  RegisterInferrer(kLiteRtOpCodeTflReduceAny,
                   AdaptToStatelessOpInferrer(InferReduce));
  RegisterInferrer(kLiteRtOpCodeTflReduceMax,
                   AdaptToStatelessOpInferrer(InferReduce));
  RegisterInferrer(kLiteRtOpCodeTflReduceMin,
                   AdaptToStatelessOpInferrer(InferReduce));
  RegisterInferrer(kLiteRtOpCodeTflReduceProd,
                   AdaptToStatelessOpInferrer(InferReduce));
  RegisterInferrer(kLiteRtOpCodeTflSum,
                   AdaptToStatelessOpInferrer(InferReduce));
  RegisterInferrer(kLiteRtOpCodeTflResizeBilinear,
                   AdaptToStatelessOpInferrer(InferResizeBilinear));
  RegisterInferrer(kLiteRtOpCodeTflResizeNearestNeighbor,
                   AdaptToStatelessOpInferrer(InferResizeNearestNeighbor));
  RegisterInferrer(kLiteRtOpCodeTflSelect,
                   AdaptToStatelessOpInferrer(InferSelect));
  RegisterInferrer(kLiteRtOpCodeTflSelectV2,
                   AdaptToStatelessOpInferrer(InferSelect));
  RegisterInferrer(kLiteRtOpCodeTflSlice,
                   AdaptToStatelessOpInferrer(InferSlice));
  RegisterInferrer(kLiteRtOpCodeTflSpaceToDepth,
                   AdaptToStatelessOpInferrer(InferSpaceToDepth));
  RegisterInferrer(kLiteRtOpCodeTflSub, AdaptToStatelessOpInferrer(InferSub));
  RegisterInferrer(kLiteRtOpCodeTflTranspose,
                   AdaptToStatelessOpInferrer(InferTranspose));
  RegisterInferrer(kLiteRtOpCodeTflTransposeConv,
                   AdaptToStatelessOpInferrer(InferTransposeConv));
  RegisterInferrer(kLiteRtOpCodeTflUnpack,
                   AdaptToStatelessOpInferrer(InferUnpack));
  RegisterInferrer(kLiteRtOpCodeTflCumsum,
                   AdaptToStatelessOpInferrer(InferCumsum));
  RegisterInferrer(kLiteRtOpCodeTflL2Normalization,
                   AdaptToStatelessOpInferrer(InferL2Normalization));
  RegisterInferrer(kLiteRtOpCodeTflReverseV2,
                   AdaptToStatelessOpInferrer(InferReverseV2));
  RegisterInferrer(kLiteRtOpCodeTflTopkV2,
                   AdaptToStatelessOpInferrer(InferTopKV2));

  // Native stateless inferrers.
  using StatelessFuncPtr =
      LiteRtStatus (*)(const ShapeInferenceContext&, InferenceResult&);
  RegisterInferrer(kLiteRtOpCodeTflShape, InferShape);
  RegisterInferrer(kLiteRtOpCodeTflRank, InferRank);
  RegisterInferrer(kLiteRtOpCodeTflReshape, InferReshape);
  RegisterInferrer(kLiteRtOpCodeTflExpandDims, InferExpandDims);
  RegisterInferrer(kLiteRtOpCodeTflSqueeze, InferSqueeze);
  RegisterInferrer(kLiteRtOpCodeTflRange, InferRange);
  RegisterInferrer(kLiteRtOpCodeTflBroadcastArgs, InferBroadcastArgs);
  RegisterInferrer(kLiteRtOpCodeTflSpaceToBatchNd, InferSpaceToBatchNd);
  RegisterInferrer(kLiteRtOpCodeTflBatchToSpaceNd, InferBatchToSpaceNd);
  RegisterInferrer(kLiteRtOpCodeTflPack,
                   static_cast<StatelessFuncPtr>(InferPack));
  RegisterInferrer(kLiteRtOpCodeTflStridedSlice,
                   static_cast<StatelessFuncPtr>(InferStridedSlice));
  RegisterInferrer(kLiteRtOpCodeTflTile,
                   static_cast<StatelessFuncPtr>(InferTile));
  RegisterInferrer(kLiteRtOpCodeTflFill, InferFill);
  RegisterInferrer(kLiteRtOpCodeTflSplit,
                   static_cast<StatelessFuncPtr>(InferSplit));
  RegisterInferrer(kLiteRtOpCodeTflSplitV, InferSplitV);
  RegisterInferrer(kLiteRtOpCodeTflGather,
                   static_cast<StatelessFuncPtr>(InferGather));

  // SHLO composite ops (e.g. `odml.scaled_dot_product_attention`) carry their
  // semantics in a separate decomposition subgraph referenced by
  // `decomposition_subgraph_index`. Unlike the stateless inferrers above, this
  // one needs the engine itself: it looks the decomposition subgraph up on
  // `model_`, pushes the composite's input shapes into that subgraph, runs
  // shape inference over its ops, and reports the decomposition's output
  // shapes back as the composite's outputs.
  //
  // Side effects: the decomposition subgraph's tensor types are updated in
  // place (so a later pass over that subgraph sees static shapes), and any
  // constant-folded data flowing through the composite is propagated via
  // `transient_data_` so downstream inferrers (Reshape, StridedSlice, ...)
  // keep working across the composite boundary.
  auto infer_shlo_composite = [this](const ShapeInferenceContext& ctx,
                                     InferenceResult& result) -> LiteRtStatus {
    const LiteRtOpT* op = ctx.GetOp();
    if (!model_ || !op) {
      return kLiteRtStatusErrorUnsupportedOpShapeInferer;
    }
    LiteRtSubgraphT* decomp_subgraph =
        litert::internal::CompositeDecomposition(*model_, *op);
    if (decomp_subgraph == nullptr) {
      return kLiteRtStatusErrorUnsupportedOpShapeInferer;
    }
    if (ctx.GetNumInputs() != decomp_subgraph->Inputs().size() ||
        ctx.GetNumOutputs() != decomp_subgraph->Outputs().size()) {
      return kLiteRtStatusErrorShapeInferenceFailed;
    }

    // Guard against cyclic decompositions (A -> B -> A, or a composite whose
    // decomposition is its own subgraph), which would otherwise recurse
    // forever. The set is scoped to the current nesting chain only.
    if (!active_composite_subgraphs_.insert(decomp_subgraph).second) {
      LITERT_LOG(LITERT_ERROR,
                 "Cyclic recursion detected in composite op decomposition");
      return kLiteRtStatusErrorShapeInferenceFailed;
    }
    absl::Cleanup active_cleanup = [&] {
      active_composite_subgraphs_.erase(decomp_subgraph);
    };

    // `transient_data_` is keyed by tensor pointer and belongs to the subgraph
    // currently being inferred. Swap in a fresh map for the decomposition so
    // nested inference can't read or clobber the outer subgraph's folded
    // data, and restore the outer map on every exit path.
    TensorDataMap saved_transient_data = std::move(transient_data_);
    transient_data_.clear();
    absl::Cleanup restore_transient = [&] {
      transient_data_ = std::move(saved_transient_data);
    };

    // Seed the decomposition inputs with the composite's input shapes, element
    // types and (if available) constant data.
    for (size_t i = 0; i < ctx.GetNumInputs(); ++i) {
      LiteRtTensorT* inner_in = decomp_subgraph->Inputs()[i];
      if (!inner_in) continue;
      Dims in_shape = ctx.GetInputShape(i);
      LiteRtElementType elem_type = ctx.GetInputElementType(i);
      if (elem_type == kLiteRtElementTypeNone &&
          inner_in->Type().first == kLiteRtRankedTensorType) {
        elem_type = inner_in->Type().second.ranked_tensor_type.element_type;
      }
      if (elem_type != kLiteRtElementTypeNone) {
        inner_in->SetType(
            MakeRankedTensorType(elem_type, absl::MakeConstSpan(in_shape)));
      }
      absl::Span<const uint8_t> in_data = ctx.GetInputData(i);
      if (!in_data.empty()) {
        transient_data_[inner_in].assign(in_data.begin(), in_data.end());
      }
    }

    // Run inference over the decomposition in topological (stored) order.
    // Nested composites recurse through this same inferrer.
    for (auto* inner_op : decomp_subgraph->Ops()) {
      if (auto status = InferOpShapes(inner_op, /*validation_only=*/false);
          status != kLiteRtStatusOk) {
        return status;
      }
    }

    // Read the decomposition's output shapes (and any folded data) back as
    // the composite op's result.
    result.output_shapes.resize(ctx.GetNumOutputs());
    for (size_t i = 0; i < ctx.GetNumOutputs(); ++i) {
      LiteRtTensorT* inner_out = decomp_subgraph->Outputs()[i];
      if (!inner_out) continue;
      if (inner_out->Type().first == kLiteRtRankedTensorType) {
        const auto& inner_layout =
            inner_out->Type().second.ranked_tensor_type.layout;
        result.output_shapes[i].assign(
            inner_layout.dimensions,
            inner_layout.dimensions + inner_layout.rank);
      }
      if (auto it = transient_data_.find(inner_out);
          it != transient_data_.end()) {
        result.propagated_data[i] = std::move(it->second);
      }
    }
    return kLiteRtStatusOk;
  };
  RegisterInferrer(kLiteRtOpCodeShloComposite, std::move(infer_shlo_composite));
}

void ShapeInferenceEngine::RegisterInferrer(LiteRtOpCode op_code,
                                            StatelessOpInferrer inferrer) {
  registry_[op_code] = std::move(inferrer);
}

LiteRtStatus ShapeInferenceEngine::InferShapes(bool validation_only,
                                               LiteRtOp* failing_op) {
  transient_data_.clear();
  if (!model_) {
    LITERT_LOG(LITERT_ERROR, "Model is null.");
    return kLiteRtStatusErrorShapeInferenceFailed;
  }
  for (auto* subgraph : model_->Subgraphs()) {
    if (auto status =
            InferSubgraphShapes(subgraph, validation_only, failing_op);
        status != kLiteRtStatusOk) {
      return status;
    }
  }
  return kLiteRtStatusOk;
}

LiteRtStatus ShapeInferenceEngine::InferSubgraphShapes(
    LiteRtSubgraphT* subgraph, bool validation_only, LiteRtOp* failing_op) {
  transient_data_.clear();
  for (auto* op : subgraph->Ops()) {
    if (auto status = InferOpShapes(op, validation_only);
        status != kLiteRtStatusOk) {
      if (failing_op) *failing_op = op;
      return status;
    }
  }
  return kLiteRtStatusOk;
}

LiteRtStatus ShapeInferenceEngine::InferOpShapes(LiteRtOpT* op,
                                                 bool validation_only) {
  GraphShapeInferenceContext ctx(*op, transient_data_);
  InferenceResult result;
  result.output_shapes.resize(op->NumOutputs());

  if (auto status = InferOpShapes(ctx, result); status != kLiteRtStatusOk) {
    return status;
  }

  for (size_t i = 0; i < op->Outputs().size(); ++i) {
    if (i >= result.output_shapes.size() || op->Outputs()[i] == nullptr) {
      continue;
    }
    auto& tensor = op->Output(i);
    const auto& shape = result.output_shapes[i];

    if (validation_only) {
      if (tensor.Type().first == kLiteRtRankedTensorType) {
        const auto& existing_shape =
            tensor.Type().second.ranked_tensor_type.layout;
        if (existing_shape.rank != (int32_t)shape.size()) {
          LITERT_LOG(LITERT_ERROR,
                     "Rank mismatch for output tensor after shape inference.");
          return kLiteRtStatusErrorShapeInferenceFailed;
        }
        for (size_t d = 0; d < shape.size(); ++d) {
          if (existing_shape.dimensions[d] != -1 && shape[d] != -1 &&
              existing_shape.dimensions[d] != shape[d]) {
            LITERT_LOG(LITERT_ERROR,
                       "Dimension mismatch for output tensor after shape "
                       "inference.");
            return kLiteRtStatusErrorShapeInferenceFailed;
          }
        }
      }
    } else {
      // For non-validation runs, ensure we don't accidentally resize constant
      // tensors.
      if (tensor.Weights().Buffer().Size() > 0) {
        if (tensor.Type().first == kLiteRtRankedTensorType) {
          const auto& existing_shape =
              tensor.Type().second.ranked_tensor_type.layout;
          if (existing_shape.rank != (int32_t)shape.size()) {
            return kLiteRtStatusErrorShapeInferenceFailed;
          }
          for (size_t d = 0; d < shape.size(); ++d) {
            if (existing_shape.dimensions[d] != shape[d]) {
              return kLiteRtStatusErrorShapeInferenceFailed;
            }
          }
        }
      }

      if (shape.size() > LITERT_TENSOR_MAX_RANK) {
        return kLiteRtStatusErrorShapeInferenceFailed;
      }

      // Preserve element type while updating the shape.
      LiteRtElementType element_type = kLiteRtElementTypeNone;
      if (tensor.Type().first == kLiteRtRankedTensorType) {
        element_type = tensor.Type().second.ranked_tensor_type.element_type;
      } else if (tensor.Type().first == kLiteRtUnrankedTensorType) {
        element_type = tensor.Type().second.unranked_tensor_type.element_type;
      }

      if (element_type != kLiteRtElementTypeNone) {
        tensor.SetType(
            MakeRankedTensorType(element_type, absl::MakeSpan(shape)));
      }
    }

    // Always update transient data to allow downstream ops to resolve shapes.
    if (auto it = result.propagated_data.find(i);
        it != result.propagated_data.end()) {
      transient_data_[&tensor] = it->second;
    }
  }

  return kLiteRtStatusOk;
}

LiteRtStatus ShapeInferenceEngine::SpecializeSubgraph(
    LiteRtSubgraphT* subgraph, absl::Span<Dims> input_shapes,
    LiteRtSubgraphT** new_subgraph) {
  if (!model_ || !subgraph || !new_subgraph) {
    return kLiteRtStatusErrorShapeInferenceFailed;
  }

  if (input_shapes.size() != subgraph->Inputs().size()) {
    return kLiteRtStatusErrorShapeInferenceFailed;
  }

  auto& dest = model_->EmplaceSubgraph();
  *new_subgraph = &dest;

  absl::flat_hash_map<LiteRtTensorT*, LiteRtTensorT*> tensor_map;
  for (auto* tensor : subgraph->Tensors()) {
    LITERT_ASSIGN_OR_RETURN(tensor_map[tensor], MakeClone(dest, *tensor));
  }

  // Remap blockwise quantization tensor pointers to the cloned tensors.
  for (auto* tensor : dest.Tensors()) {
    if (tensor->Qparams().first == kLiteRtQuantizationBlockWise) {
      auto& block_wise = tensor->Qparams().second.block_wise;
      if (block_wise.scales) {
        auto it = tensor_map.find(block_wise.scales);
        if (it != tensor_map.end()) {
          block_wise.scales = it->second;
        }
      }
      if (block_wise.zero_points) {
        auto it = tensor_map.find(block_wise.zero_points);
        if (it != tensor_map.end()) {
          block_wise.zero_points = it->second;
        }
      }
    }
  }

  for (auto* input : subgraph->Inputs()) {
    dest.Inputs().push_back(tensor_map[input]);
  }
  for (auto* output : subgraph->Outputs()) {
    dest.Outputs().push_back(tensor_map[output]);
  }

  for (auto* op : subgraph->Ops()) {
    auto& new_op = MakeClone(dest, *op);
    for (auto* input : op->Inputs()) {
      AttachInput(tensor_map[input], new_op);
    }
    for (auto* output : op->Outputs()) {
      AttachOutput(tensor_map[output], new_op);
    }
  }

  for (size_t i = 0; i < input_shapes.size(); ++i) {
    auto& input_tensor = dest.Input(i);
    LiteRtElementType element_type = kLiteRtElementTypeNone;
    if (input_tensor.Type().first == kLiteRtRankedTensorType) {
      element_type = input_tensor.Type().second.ranked_tensor_type.element_type;
    } else if (input_tensor.Type().first == kLiteRtUnrankedTensorType) {
      element_type =
          input_tensor.Type().second.unranked_tensor_type.element_type;
    }

    if (element_type != kLiteRtElementTypeNone) {
      input_tensor.SetType(
          MakeRankedTensorType(element_type, absl::MakeSpan(input_shapes[i])));
    }
  }

  return InferSubgraphShapes(&dest);
}

LiteRtStatus ShapeInferenceEngine::InferOpShapes(
    const ShapeInferenceContext& ctx, InferenceResult& result) {
  auto it = registry_.find(ctx.GetOpCode());
  if (it == registry_.end()) {
    return kLiteRtStatusErrorUnsupportedOpShapeInferer;
  }
  return it->second(ctx, result);
}

namespace {

struct PendingShapeUpdate {
  LiteRtTensor tensor = nullptr;
  LiteRtElementType element_type = kLiteRtElementTypeNone;
  const Dims* shape = nullptr;
};

Expected<PendingShapeUpdate> ValidateTensorShapeUpdate(LiteRtTensor tensor,
                                                       const Dims& shape) {
  if (tensor == nullptr) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Target tensor is null");
  }
  if (shape.size() > LITERT_TENSOR_MAX_RANK) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Input shape exceeds LITERT_TENSOR_MAX_RANK");
  }
  for (int32_t d : shape) {
    if (d <= 0 && d != -1) {
      return Unexpected(kLiteRtStatusErrorInvalidArgument,
                        "Input shape dimensions must be positive or -1");
    }
  }
  LiteRtElementType element_type = kLiteRtElementTypeNone;
  if (tensor->Type().first == kLiteRtRankedTensorType) {
    element_type = tensor->Type().second.ranked_tensor_type.element_type;
  } else if (tensor->Type().first == kLiteRtUnrankedTensorType) {
    element_type = tensor->Type().second.unranked_tensor_type.element_type;
  }
  if (element_type == kLiteRtElementTypeNone) {
    return Unexpected(kLiteRtStatusErrorUnsupported,
                      "Unknown input tensor element type");
  }
  return PendingShapeUpdate{
      .tensor = tensor, .element_type = element_type, .shape = &shape};
}

}  // namespace

Expected<LiteRtSubgraph> ShapeInferenceEngine::ApplyInputShapes(
    absl::string_view signature_key, absl::Span<const Dims> positional_inputs,
    absl::Span<const std::pair<std::string, Dims>> tensor_inputs,
    absl::Span<const std::pair<std::string, Dims>> signature_inputs) {
  if (!model_) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument, "Model is null");
  }

  int num_methods = (!positional_inputs.empty() ? 1 : 0) +
                    (!tensor_inputs.empty() ? 1 : 0) +
                    (!signature_inputs.empty() ? 1 : 0);
  if (num_methods == 0) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "No input shapes provided");
  }
  if (num_methods > 1) {
    return Unexpected(
        kLiteRtStatusErrorInvalidArgument,
        "Only one of positional, tensor-name, or signature-name input "
        "shapes can be applied per signature");
  }

  LiteRtSubgraph subgraph = nullptr;
  LiteRtSignature signature = nullptr;
  std::optional<LiteRtSignatureT> default_signature;

  if (!signature_key.empty()) {
    auto sig_res = model_->FindSignature(signature_key);
    if (!sig_res) {
      return Unexpected(sig_res.Error().Status(),
                        absl::StrCat("Signature not found: ", signature_key));
    }
    signature = &sig_res->get();
    subgraph = &signature->GetSubgraph();
  } else if (!model_->Signatures().empty()) {
    signature = model_->Signatures()[0];
    subgraph = &signature->GetSubgraph();
  } else {
    if (model_->NumSubgraphs() == 0) {
      return Unexpected(kLiteRtStatusErrorInvalidArgument,
                        "Model has no subgraphs");
    }
    subgraph = model_->MainSubgraph();
  }

  std::vector<PendingShapeUpdate> pending_updates;
  if (!positional_inputs.empty()) {
    if (positional_inputs.size() != subgraph->Inputs().size()) {
      return Unexpected(kLiteRtStatusErrorInvalidArgument,
                        absl::StrCat("Number of positional inputs (",
                                     positional_inputs.size(),
                                     ") does not match subgraph inputs (",
                                     subgraph->Inputs().size(), ")"));
    }
    pending_updates.reserve(positional_inputs.size());
    for (size_t i = 0; i < positional_inputs.size(); ++i) {
      LITERT_ASSIGN_OR_RETURN(PendingShapeUpdate update,
                              ValidateTensorShapeUpdate(subgraph->Inputs()[i],
                                                        positional_inputs[i]));
      pending_updates.push_back(update);
    }
  } else if (!tensor_inputs.empty()) {
    pending_updates.reserve(tensor_inputs.size());
    for (const auto& [tensor_name, shape] : tensor_inputs) {
      LiteRtTensor found = nullptr;
      for (auto* tensor : subgraph->Inputs()) {
        if (tensor != nullptr && tensor->Name() == tensor_name) {
          found = tensor;
          break;
        }
      }
      if (!found) {
        return Unexpected(
            kLiteRtStatusErrorNotFound,
            absl::StrCat("Subgraph input tensor not found: ", tensor_name));
      }
      LITERT_ASSIGN_OR_RETURN(PendingShapeUpdate update,
                              ValidateTensorShapeUpdate(found, shape));
      pending_updates.push_back(update);
    }
  } else if (!signature_inputs.empty()) {
    if (signature == nullptr) {
      default_signature = MakeDefaultSignature(subgraph);
      signature = &*default_signature;
    }
    pending_updates.reserve(signature_inputs.size());
    for (const auto& [input_name, shape] : signature_inputs) {
      auto tensor_res = signature->FindInputTensor(input_name);
      if (!tensor_res) {
        return Unexpected(
            tensor_res.Error().Status(),
            absl::StrCat("Signature input not found: ", input_name));
      }
      LITERT_ASSIGN_OR_RETURN(PendingShapeUpdate update,
                              ValidateTensorShapeUpdate(*tensor_res, shape));
      pending_updates.push_back(update);
    }
  }

  // Snapshot original tensor types so the model is left untouched if
  // InferSubgraphShapes fails midway through propagation.
  std::vector<std::pair<LiteRtTensor, TensorType>> saved_types;
  for (auto* sg : model_->Subgraphs()) {
    if (sg == nullptr) continue;
    for (auto* t : sg->Tensors()) {
      if (t != nullptr) {
        saved_types.emplace_back(t, t->Type());
      }
    }
  }

  for (const PendingShapeUpdate& update : pending_updates) {
    update.tensor->SetType(MakeRankedTensorType(update.element_type,
                                                absl::MakeSpan(*update.shape)));
  }

  LiteRtOp failing_op = nullptr;
  if (auto status =
          InferSubgraphShapes(subgraph, /*validation_only=*/false, &failing_op);
      status != kLiteRtStatusOk) {
    for (const auto& [t, type] : saved_types) {
      t->SetType(type);
    }
    if (failing_op != nullptr) {
      if (failing_op->OpCode() == kLiteRtOpCodeTflCustom) {
        if (auto custom_code = failing_op->CustomCode();
            custom_code.HasValue()) {
          return Unexpected(
              status,
              absl::StrCat("Shape inference failed on subgraph at "
                           "custom op '",
                           custom_code.Value(), "' (op_code=",
                           static_cast<int>(failing_op->OpCode()), ")"));
        }
      }
      return Unexpected(
          status,
          absl::StrCat("Shape inference failed on subgraph at op (op_code=",
                       static_cast<int>(failing_op->OpCode()), ")"));
    }
    return Unexpected(status, "Shape inference failed on subgraph");
  }
  return subgraph;
}

}  // namespace litert::internal
