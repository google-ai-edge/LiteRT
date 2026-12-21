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

// Members of TensorRtGraphBuilder. The layer table describes routing, not a
// replacement for it: a prefetch miss must never change the computed experts.
#include "third_party/odml/litert/litert/vendors/nvidia/compiler/mamba2_lowering.inc"

private:
struct NemotronMoeLayer {
  int32_t index;
  LiteRtOp moe_op;
  LiteRtTensor topk_indices;
  LiteRtOp router_fc;
  LiteRtTensor router_input;
  LiteRtTensor residual_in = nullptr;
  LiteRtTensor pre_residual_in = nullptr;
  LiteRtTensor norm_weight = nullptr;
  float norm_eps = 0;
  LiteRtTensor score_bias = nullptr;
  int32_t experts;
  int32_t top_k;
  int32_t rows;
};

static int32_t NemotronSelectPrefetch(const int32_t* ids, int32_t count,
                                      int32_t experts,
                                      const uint64_t* resident_bitmap,
                                      int32_t max_out, int32_t* out) {
  if (!ids || !out || experts <= 0 || max_out <= 0) return 0;
  int32_t written = 0;
  for (int32_t i = 0; i < count && written < max_out; ++i) {
    const int32_t id = ids[i];
    if (id < 0 || id >= experts ||
        (resident_bitmap && (resident_bitmap[id / 64] & (uint64_t{1} << (id % 64)))) ||
        std::find(out, out + written, id) != out + written) continue;
    out[written++] = id;
  }
  return written;
}

// Recover an optional residual only from a recognized norm. Failure to do so
// does not hide an otherwise valid exact router from a prefetch consumer.
static void NemotronRouterResidual(const compiler::Tensor& x,
                                   NemotronMoeLayer& layer) {
  using compiler::Tensor;
  const auto norm = x.GetDefiningOp();
  if (!norm || norm->Inputs().size() != 2) return;
  const auto inputs = norm->Inputs();
  if (!inputs[1].IsConstant() || !mamba2_internal::IsFloat(inputs[1])) return;
  LiteRtTensor residual = nullptr;
  float eps = 0;
  if (norm->Is(kLiteRtOpCodeShloComposite)) {
    compiler::RmsNormOpts opts;
    if (opts.InitFromOp(x.ctx(), norm->Get()) != kLiteRtStatusOk ||
        opts.name != compiler::CompositeOptions::kRmsNorm) return;
    eps = opts.epsilon;
    residual = inputs[0].Get();
  } else if (norm->Is(kLiteRtOpCodeTflMul)) {
    const auto scale = inputs[0].GetDefiningOp();
    if (!scale || !scale->Is(kLiteRtOpCodeTflMul) || scale->Inputs().size() != 2) return;
    const auto factors = scale->Inputs();
    const auto rsqrt = factors[1].GetDefiningOp();
    if (!rsqrt || !rsqrt->Is(kLiteRtOpCodeTflRsqrt) || !rsqrt->Input(0)) return;
    const auto add = rsqrt->Input(0)->GetDefiningOp();
    if (!add || !add->Is(kLiteRtOpCodeTflAdd) || add->Inputs().size() != 2) return;
    const auto epsilon = mamba2_internal::Floats(*add->Input(1), 1);
    const auto mean = add->Input(0)->GetDefiningOp();
    if (epsilon.empty() || !mean || !mean->Is(kLiteRtOpCodeTflMean) ||
        mean->Inputs().size() != 2) return;
    const auto axis = *mean->Input(1);
    const int rank = static_cast<int>(mamba2_internal::ShapeOf(x).size());
    if (!mamba2_internal::Integers(axis, {-1}) &&
        !mamba2_internal::Integers(axis, {rank - 1})) return;
    const auto square = mean->Input(0)->GetDefiningOp();
    if (!square || !square->Is(kLiteRtOpCodeTflMul) ||
        square->Input(0) != factors[0] || square->Input(1) != factors[0]) return;
    eps = epsilon.front();
    residual = factors[0].Get();
  }
  if (!residual || !std::isfinite(eps) || eps <= 0) return;
  layer.norm_eps = eps;
  layer.norm_weight = inputs[1].Get();
  layer.residual_in = residual;
  const auto previous = Tensor(x.ctx(), residual).GetDefiningOp();
  if (!previous || !previous->Is(kLiteRtOpCodeTflAdd) ||
      previous->Inputs().size() != 2) return;
  const Tensor before = *previous->Input(0);
  if (!before.HasWeights() && mamba2_internal::ShapeOf(before) ==
                                  mamba2_internal::ShapeOf(x)) {
    layer.pre_residual_in = before.Get();
  }
}

static std::vector<NemotronMoeLayer> FindNemotronMoeLayers(
    const compiler::Subgraph& graph) {
  std::vector<NemotronMoeLayer> layers;
  for (const auto& op : graph.Ops()) {
    if (!op.Is(kLiteRtOpCodeTflCustom)) continue;
    const auto code = op.CustomCode();
    if (!code) continue;
    const bool is_lut_moe = *code == "odml.lut_moe";
    if (*code != "moe" && !is_lut_moe) continue;
    const auto ids = op.Input(is_lut_moe ? 1 : 2);
    if (!ids || ids->ElementType() != ElementType::Int32) {
      continue;
    }
    const auto dims = mamba2_internal::ShapeOf(*ids);
    if (dims.size() != 3 || dims[0] != 1 || dims[1] <= 0 || dims[2] <= 0) continue;
    auto indices = *ids;
    auto top = indices.GetDefiningOp();
    if (top && top->Is(kLiteRtOpCodeTflReshape) && top->Input(0)) {
      indices = *top->Input(0);
      top = indices.GetDefiningOp();
    }
    if (!top || !top->Is(kLiteRtOpCodeTflTopkV2) || top->Output(1) != indices ||
        !top->Input(0) || !top->Input(1) ||
        !mamba2_internal::Integers(*top->Input(1), {dims[2]})) continue;
    const auto scores = *top->Input(0);
    const auto logits = mamba2_internal::ShapeOf(scores);
    if ((logits.size() != 2 && logits.size() != 3) ||
        (logits.size() == 3 && logits[0] != 1) ||
        logits[logits.size() - 2] != dims[1] || logits.back() < dims[2]) continue;
    auto sigmoid = scores.GetDefiningOp();
    LiteRtTensor bias = nullptr;
    if (sigmoid && sigmoid->Is(kLiteRtOpCodeTflAdd) && sigmoid->Input(0) &&
        sigmoid->Input(1) && sigmoid->Input(1)->IsConstant()) {
      bias = sigmoid->Input(1)->Get();
      sigmoid = sigmoid->Input(0)->GetDefiningOp();
    }
    if (!sigmoid || !sigmoid->Is(kLiteRtOpCodeTflLogistic) || !sigmoid->Input(0)) continue;
    const auto fc = sigmoid->Input(0)->GetDefiningOp();
    if (!fc || !mamba2_internal::IsProjection(*fc) || !fc->Input(0) ||
        !fc->Input(1) || mamba2_internal::ShapeOf(*sigmoid->Input(0)) != logits) continue;
    NemotronMoeLayer layer{};
    layer.index = static_cast<int32_t>(layers.size());
    layer.moe_op = op.Get();
    layer.topk_indices = ids->Get();
    layer.router_fc = fc->Get();
    layer.router_input = fc->Input(0)->Get();
    layer.score_bias = bias;
    layer.experts = logits.back();
    layer.top_k = dims[2];
    layer.rows = dims[1];
    NemotronRouterResidual(*fc->Input(0), layer);
    layers.push_back(layer);
  }
  return layers;
}

std::vector<NemotronMoeLayer> nemotron_moe_layers_;

Expected<void> FindNemotronBlocks(const compiler::Subgraph& graph) {
  nemotron_moe_layers_ = FindNemotronMoeLayers(graph);
  return FindMamba2Blocks(graph);
}
